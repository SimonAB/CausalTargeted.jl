"""
    LongitudinalPPIResult

Estimates for independent subjects, with one row of `ic` per subject and
one column per reported parameter. `covariance` is the covariance of the
estimate. `se`, `ci_lower` and `ci_upper` give marginal Wald inference at
`diagnostics.level`. Intervals on the probability scale are untruncated.

`wov` records the prediction-free fit. `contrasts` stacks observed minus
reference roots in mask order, and `augmentation` maps those contrasts to
the reported scale. For a change in means, augmentation uses the entire
visit vector before taking the change. `diagnostics` records numerical rank,
mask order, uncertainty correction and observation support. See
[`run_longitudinal_ppi`](@ref) for assumptions and examples.
"""
struct LongitudinalPPIResult{S,D}
    spec::S
    method::Symbol
    estimate::Vector{Float64}
    ic::Matrix{Float64}
    covariance::Matrix{Float64}
    se::Vector{Float64}
    ci_lower::Vector{Float64}
    ci_upper::Vector{Float64}
    wov::Vector{Float64}
    contrasts::Vector{Float64}
    augmentation::Matrix{Float64}
    diagnostics::D
end

# Li, Chen & Wu (2026), Corollary 1 and Supplementary Remark S1.
# Rows are independent subjects. The factors 1/n cancel in the regression.
# Drop numerically null directions of the contrast Gram matrix only. Each
# component estimating equation must already have an identified root.
function _ppi_projection(ic::Matrix{Float64}, D::Matrix{Float64})
    n, k = size(D)
    k == 0 && return zeros(size(ic, 2), 0), 0, 0.0
    gram = Symmetric(D' * D)
    eig = eigen(gram)
    tol = max(k, 1) * eps(Float64) * maximum(abs, eig.values)
    active = findall(>(tol), eig.values)
    r = length(active)
    r == 0 && return zeros(size(ic, 2), k), 0, tol
    r < n || throw(ArgumentError("contrast rank exhausts the subject sample"))
    V = eig.vectors[:, active]
    W = ((ic' * D) * V * Diagonal(inv.(eig.values[active]))) * V'
    return W, r, tol
end

# Equations S14–S16 use uncentred influence cross-products. Differentiating
# the estimated W would introduce a higher-order term since E[Δ] = 0.
function _ppi_finish(spec, method::Symbol, base, refs, diagnostics;
                     level, correction, wov = base.estimate)
    n, d = size(base.ic)
    n > 1 || throw(ArgumentError("inference requires at least two subjects"))
    0 < level < 1 || throw(ArgumentError("level must be between zero and one"))
    correction in (:none, :md, :df) || throw(ArgumentError("unknown correction"))
    correction === :df && n <= d && throw(ArgumentError("df correction requires n > d"))
    k = d * length(refs)
    D = Matrix{Float64}(undef, n, k)
    Δ = Vector{Float64}(undef, k)
    null_columns = Int[]
    for (j, pair) in enumerate(refs)
        idx = (j-1)*d+1:j*d
        Δ[idx] .= pair.observed.estimate .- pair.reference.estimate
        D[:, idx] .= pair.observed.ic .- pair.reference.ic
        # A constant prediction can leave floating-point residuals even when
        # the population contrast vanishes. A tolerance relative only to D'D
        # would then amplify round-off if *all* contrasts were constant.
        # Compare each column in its own units with the two reference roots.
        for (a, col) in enumerate(idx)
            scale = max(abs(pair.observed.estimate[a]), abs(pair.reference.estimate[a]),
                        norm(view(pair.observed.ic, :, a)) / sqrt(n),
                        norm(view(pair.reference.ic, :, a)) / sqrt(n))
            if isfinite(scale) && norm(view(D, :, col)) <= sqrt(n * eps(Float64)) * scale
                fill!(view(D, :, col), 0.0)
                push!(null_columns, col)
            end
        end
    end
    all(isfinite, D) && all(isfinite, Δ) || throw(ArgumentError("non-finite prediction contrast"))
    W, r, tol = _ppi_projection(base.ic, D)
    θ = base.estimate - W * Δ
    ic = base.ic - D * W'
    # A difference of marginal means uses all observed visits, including
    # subjects who supplied only one of the two outcomes.
    target = spec.target
    if target isa VisitMeanChange
        a, b = target.from, target.to
        θ = [θ[b] - θ[a]]
        wov = [wov[b] - wov[a]]
        ic = ic[:, b:b] - ic[:, a:a]
        W = W[b:b, :] - W[a:a, :]
    elseif target isa ConditionalAcquisition
        θ_num, θ_den = θ[1], θ[2]
        wov_num, wov_den = wov[1], wov[2]
        isfinite(wov_den) && wov_den > 1e-12 ||
            throw(ArgumentError("conditional acquisition denominator E[1 - Y_$(target.from)] must be positive; got $wov_den"))
        isfinite(θ_den) && θ_den > 1e-12 ||
            throw(ArgumentError("augmented conditional acquisition denominator E[1 - Y_$(target.from)] must be positive; got $θ_den"))
        ψ = θ_num / θ_den
        θ = [ψ]
        wov = [wov_num / wov_den]
        ic = (ic[:, 1:1] .- ψ .* ic[:, 2:2]) ./ θ_den
        W = (W[1:1, :] .- ψ .* W[2:2, :]) ./ θ_den
    end
    # MD is applied inside each Gaussian root before the projection (§S5.1).
    scale = correction === :df ? n / (n - d) : 1.0
    covariance = (ic' * ic) .* (scale / n^2)
    all(isfinite, covariance) && all(isfinite, θ) ||
        throw(ArgumentError("non-finite estimate or covariance"))
    se = sqrt.(diag(covariance))
    radius = cquantile(Normal(), (1 - level) / 2) .* se
    info = merge(diagnostics, (; rank = r, rank_tolerance = tol, null_columns, correction, level,
                                masks = [pair.mask for pair in refs]))
    return LongitudinalPPIResult(spec, method, θ, ic, covariance, se, θ - radius,
                                 θ + radius, copy(wov), Δ, W, info)
end
