# SPDX-License-Identifier: MIT

# Each additive term has a design, a visit-set index and one or two
# positions in that set. Grouping all terms together gives the WCC comparator
# without changing the full-data estimating function.
struct _PPITerm
    X::Matrix{Float64}
    group::Int
    first::Int
    last::Int
    interval::Float64
end

function _ppi_term_group(sets, visits)
    covering = findall(g -> issubset(visits, g), sets)
    minlen = minimum(length(sets[k]) for k in covering)
    return only(filter(k -> length(sets[k]) == minlen, covering))
end

function _ppi_design(df, spec)
    T = length(spec.times)
    target = spec.target
    common = target isa PairwiseSlope ?
        _ppi_columns(df, target.covariates; intercept = true) : zeros(0, 0)
    d_means = target isa VisitPairTransition ? length(target.pairs) :
              target isa ConditionalAcquisition ? 2 : T
    terms = _PPITerm[]
    for (l, visits) in enumerate(_ppi_terms(target, T))
        j = _ppi_term_group(spec.visit_sets, visits)
        group = spec.visit_sets[j]
        a, b = first(visits), last(visits)
        X = if target isa PairwiseSlope
            common
        elseif target isa LongitudinalLinearModel
            _ppi_columns(df, target.designs[a]; intercept = true)
        elseif target isa VisitPairTransition || target isa ConditionalAcquisition
            basis = zeros(nrow(df), d_means)
            basis[:, l] .= 1
            basis
        else
            basis = zeros(nrow(df), T)
            basis[:, a] .= 1
            basis
        end
        push!(terms, _PPITerm(X, j, findfirst(==(a), group),
                             findfirst(==(b), group), spec.times[b] - spec.times[a]))
    end
    return terms
end

function _ppi_responses(panel, rule, W)
    (; Y, pred, sets, terms, target) = panel
    z = zeros(size(Y, 1), length(terms))
    for (l, term) in pairs(terms)
        j = term.group
        g, mask = sets[j], rule[j]
        a, b = term.first, term.last
        left = !isempty(mask) && mask[a] ? Y : pred
        right = !isempty(mask) && mask[b] ? Y : pred
        for i in axes(Y, 1)
            # Never read a missing outcome, even as part of a zero product.
            iszero(W[i,j]) && continue
            y = left[i,g[a]]
            if target isa VisitPairTransition
                z[i,l] = (1.0 - y) * right[i,g[b]]
            elseif target isa ConditionalAcquisition
                z[i,l] = l == 1 ? (1.0 - y) * right[i,g[b]] : (1.0 - y)
            else
                z[i,l] = a == b ? y : (right[i,g[b]] - y) / term.interval
            end
        end
    end
    return z
end

# Weighted least squares gives the exact linear root and initialises the
# smoothed median solve (Supplement eq. S32). h=0 denotes a linear target.
function _ppi_equation(terms, W, z, θ, h)
    d = length(θ)
    score, info = zeros(d), zeros(d,d)
    residual = similar(z)
    deriv = zeros(size(z, 1))
    objective = 0.0
    for (l, term) in pairs(terms)
        X, w = term.X, view(W, :, term.group)
        r = view(residual, :, l)
        mul!(r, X, θ)
        for i in axes(z, 1)
            e = z[i,l] - r[i]
            if iszero(h)
                r[i] = w[i] * e
                deriv[i] = w[i]
            else
                u = e / h
                r[i] = w[i] * erf(u / sqrt(2.0))
                deriv[i] = w[i] * sqrt(2 / π) * exp(-0.5u^2) / h
                objective += e * r[i] + h^2 * deriv[i]
            end
        end
        mul!(score, X', r, 1.0, 1.0)
        mul!(info, X', X .* deriv, 1.0, 1.0)
    end
    return (; score, info, residual, objective)
end

function _ppi_solve(terms, W, z, h)
    d = size(first(terms).X, 2)
    eq = _ppi_equation(terms, W, z, zeros(d), 0.0)
    H = _ppi_factor(eq.info, "weighted design")
    θ = H \ eq.score
    if iszero(h)
        return θ, H, _ppi_equation(terms, W, z, θ, 0.0)
    end
    for iter in 1:80
        eq = _ppi_equation(terms, W, z, θ, h)
        H = _ppi_factor(eq.info, "smoothed slope Jacobian")
        step = H \ eq.score
        norm(step, Inf) <= 1e-9 * (1 + norm(θ, Inf)) && return θ, H, eq
        # Backtrack on the integrated smoothed score. Large residuals can
        # otherwise send an undamped Newton step into a region of zero curvature.
        rate = 1.0
        while rate > 1e-10
            trial = _ppi_equation(terms, W, z, θ + rate * step, h)
            trial.objective <= eq.objective + 1e-12 * abs(eq.objective) && break
            rate /= 2
        end
        rate > 1e-10 || throw(ArgumentError("smoothed slope line search failed"))
        θ .+= rate .* step
    end
    throw(ArgumentError("smoothed slope equation did not converge"))
end

# Mancl–DeRouen correction in Supplement §S5.1. The push-through identity
# H⁻¹ Xᵢ' Ωᵢ (I - Xᵢ H⁻¹ Xᵢ' Ωᵢ)⁻¹ = (H - Hᵢ)⁻¹ Xᵢ' Ωᵢ
# avoids constructing a visit-by-visit leverage matrix for each subject.
function _ppi_md!(ic, score, terms, W, info)
    n, d = size(ic)
    tmp = similar(info)
    for i in 1:n
        copyto!(tmp, info)
        for term in terms
            w = W[i,term.group]
            for a in 1:d, b in 1:d
                tmp[a,b] -= w * term.X[i,a] * term.X[i,b]
            end
        end
        H = cholesky!(Symmetric(tmp); check = false)
        issuccess(H) || throw(ArgumentError("unit leverage prevents :md at row $i"))
        ic[i,:] .= n .* (H \ view(score, i, :))
    end
end

function _ppi_root(panel, rule, ref, correction)
    (; R, P, sets, terms, nuisance, case_weights, bandwidth) = panel
    W, factors = _ppi_weights(R, P, sets, rule, ref, case_weights)
    if panel.target isa VisitPairTransition || panel.target isa ConditionalAcquisition
        for term in terms
            any(!iszero, view(W, :, term.group)) ||
                throw(ArgumentError("empty support for visit set $(sets[term.group]) under $ref"))
        end
    end
    z = _ppi_responses(panel, rule, W)
    estimate, H, eq = _ppi_solve(terms, W, z, bandwidth)
    n, d = size(R, 1), length(estimate)
    score, adjustment = zeros(n,d), zeros(n,d)
    for (l, term) in pairs(terms)
        weighted = term.X .* view(eq.residual, :, l)
        score .+= weighted
        # For logistic observation designs, ∂ log(w)/∂αₜ =
        # (pₜ - rₜ) xₜ on contributing rows, even in missing-exact roots.
        # The derivative always uses the uncorrected residuals (§S5.1).
        for (t, observed) in factors[term.group]
            haskey(nuisance, t) || continue
            fit = nuisance[t]
            B = fit.X' * (weighted .* (view(P, :, t) .- observed))
            mul!(adjustment, fit.ic, B, 1.0, 1.0)
        end
    end
    ic = adjustment / H
    if correction === :md
        corrected = similar(score)
        _ppi_md!(corrected, score, terms, W, eq.info)
        ic .+= corrected
    else
        ic .+= n .* (score / H)
    end
    all(isfinite, ic) && all(isfinite, estimate) ||
        throw(ArgumentError("non-finite estimate or influence value"))
    diagnostics = map(eachcol(W)) do w
        s = sum(abs2, w)
        (; contributing = count(!iszero, w), maximum_weight = maximum(w),
           effective_n = iszero(s) ? 0.0 : sum(w)^2 / s)
    end
    return (; estimate, ic), diagnostics
end
