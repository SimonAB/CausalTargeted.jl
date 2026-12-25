# SPDX-License-Identifier: MIT

# Only outcome columns may contain missing values. In particular, a missing
# history is never replaced silently by a zero in a fitted response model.
function _ppi_columns(df, names; intercept = false)
    x = ones(nrow(df), length(names) + intercept)
    for (j, name) in enumerate(names)
        for (i, v) in enumerate(df[!, name])
            v isa Real && isfinite(v) ||
                throw(ArgumentError("expected a complete finite numeric column $name"))
            x[i, j + intercept] = v
        end
    end
    return x
end

function _ppi_is_independent(basis::Vector{Vector{Float64}}, v::Vector{Float64})::Bool
    r = copy(v)
    for _ in 1:2
        for q in basis
            r .-= dot(q, r) .* q
        end
    end
    nr = norm(r)
    if nr > 1e-10 * max(1.0, norm(v))
        push!(basis, r ./ nr)
        return true
    end
    return false
end

function _ppi_observation_design(df, names)
    n = nrow(df)
    cols = Vector{Float64}[ones(n)]
    basis = Vector{Float64}[ones(n) ./ sqrt(n)]
    for name in names
        raw = df[!, name]
        has_miss = false
        for v in raw
            if ismissing(v)
                has_miss = true
            elseif !(v isa Real && isfinite(v))
                throw(ArgumentError("expected a finite numeric (or missing) history column $name"))
            end
        end
        if !has_miss
            vec = Float64[Float64(v) for v in raw]
            push!(cols, vec)
            _ppi_is_independent(basis, vec)
        else
            obs_sum = 0.0
            obs_count = 0
            @inbounds for v in raw
                if !ismissing(v)
                    obs_sum += Float64(v)
                    obs_count += 1
                end
            end
            obs_count > 0 || throw(ArgumentError(
                "cannot impute history covariate :$name because it has no observed values",
            ))
            fill_val = obs_sum / obs_count
            filled = Vector{Float64}(undef, n)
            miss_ind = Vector{Float64}(undef, n)
            @inbounds for i in 1:n
                v = raw[i]
                if ismissing(v)
                    filled[i] = fill_val
                    miss_ind[i] = 1.0
                else
                    filled[i] = Float64(v)
                    miss_ind[i] = 0.0
                end
            end
            if _ppi_is_independent(basis, filled)
                push!(cols, filled)
            end
            if _ppi_is_independent(basis, miss_ind)
                push!(cols, miss_ind)
            end
        end
    end
    return reduce(hcat, cols)
end

function _ppi_factor(A, label)
    all(isfinite, A) && isposdef(Symmetric(A)) && cond(A) < inv(eps(Float64)) ||
        throw(ArgumentError("$label is unidentified or numerically singular"))
    return cholesky(Symmetric(A))
end

# Visit-specific logistic score and influence matrix. Case weights are an
# internal hook for verifying derivatives by perturbing the empirical measure.
function _ppi_logistic(X, r, case_weights, t)
    n, d = size(X)
    any(r) && !all(r) || throw(ArgumentError("constant response indicator at visit $t"))
    β = zeros(d)
    p = zeros(n)
    for iter in 1:80
        mul!(p, X, β)
        @. p = 1 / (1 + exp(-p))
        all(v -> 0 < v < 1, p) || throw(ArgumentError("separation at visit $t"))
        scores = X .* (case_weights .* (r .- p))
        info = X' * (X .* (case_weights .* p .* (1 .- p)))
        H = _ppi_factor(info, "observation model at visit $t")
        step = H \ vec(sum(scores; dims = 1))
        if norm(step, Inf) < 1e-10
            return p, (; X, ic = n .* (scores / H))
        end
        # Bound the largest logit change to avoid overshooting in sparse panels.
        β .+= step ./ max(1.0, norm(X * step, Inf) / 5)
    end
    throw(ArgumentError("logistic fit at visit $t did not converge"))
end

const _PPILogit = @NamedTuple{X::Matrix{Float64}, ic::Matrix{Float64}}
function _ppi_observation(df, spec, R, case_weights)
    n, T = size(R)
    nuisance = Dict{Int,_PPILogit}()
    obs = spec.observation
    if obs isa KnownObservation
        p = obs.probabilities
        P = p isa Matrix ? p : _ppi_columns(df, p)
        size(P) == size(R) || throw(ArgumentError("observation probabilities must have size ($n, $T)"))
    else
        P = ones(n, T)
        for t in 1:T
            t in spec.structurally_observed && continue
            cols = obs.histories[t]
            isdisjoint(cols, spec.outcomes[t:end]) ||
                throw(ArgumentError("history contains current or future outcome at visit $t"))
            X = _ppi_observation_design(df, cols)
            P[:, t], nuisance[t] = _ppi_logistic(X, view(R, :, t), case_weights, t)
        end
    end
    for t in 1:T
        if t in spec.structurally_observed
            all(view(R, :, t)) && all(isone, view(P, :, t)) ||
                throw(ArgumentError("structural visit $t must be observed with probability one"))
        else
            all(v -> 0 < v < 1, view(P, :, t)) ||
                throw(ArgumentError("probabilities at visit $t must lie strictly between zero and one"))
        end
    end
    return P, nuisance
end

# Li, Chen & Wu §3.3.2. The empty vector denotes an inadmissible
# pattern, distinct from a valid all-zero mask (eqs. 6a–6c).
function _ppi_masks(spec)
    keep = [BitVector(t in spec.structurally_observed for t in g) for g in spec.visit_sets]
    rules = Vector{BitVector}[]
    if spec.masks isa Vector
        for mask in spec.masks
            rule = [length(g) == length(mask) && !all(mask) && all((.!g) .| mask) ?
                    mask : BitVector() for g in keep]
            all(isempty, rule) && throw(ArgumentError("mask $mask is never admissible"))
            push!(rules, rule)
        end
        return rules
    end
    for k in (spec.masks === :all ? unique(length.(keep)) : Int[])
        # Enumerate only optional positions. Never enumerate all baseline
        # patterns when a long trajectory has just a few intermittent visits.
        candidates = BitVector[]
        for mandatory in unique(filter(g -> length(g) == k, keep))
            optional = findall(!, mandatory)
            m = length(optional)
            m <= 8 || throw(ArgumentError("more than 8 optional visits in one set; prespecify masks"))
            for bits in 0:(2^m - 2)
                mask = copy(mandatory)
                for (j, pos) in enumerate(optional)
                    mask[pos] = isodd(bits >> (j - 1))
                end
                push!(candidates, mask)
            end
        end
        for mask in unique(candidates)
            rule = [length(g) == k && all((.!g) .| mask) ? mask : BitVector() for g in keep]
            push!(rules, rule)
        end
    end
    # r° preserves the structural baseline and masks all optional visits.
    if any(g -> !all(g), keep)
        push!(rules, [all(g) ? BitVector() : g for g in keep])
    end
    return unique(rules)
end

# Eq. 2 and eq. 5. Store the observation factors used in each product so
# the same specification also differentiates its log weight below.
function _ppi_weights(R, P, sets, rule, ref, case_weights)
    W = repeat(case_weights, 1, length(sets))
    factors = [Pair{Int,Bool}[] for _ in sets]
    for (j, group) in pairs(sets)
        mask = rule[j]
        isempty(mask) && continue
        for (k,t) in pairs(group)
            ref == :va_ppi_f && !mask[k] && continue
            observed = ref == :observed || mask[k]
            push!(factors[j], t => observed)
            for i in axes(R, 1)
                if R[i,t] == observed
                    W[i,j] /= observed ? P[i,t] : 1 - P[i,t]
                else
                    W[i,j] = 0.0
                end
            end
        end
    end
    all(isfinite, W) || throw(ArgumentError("visit-set weights overflowed"))
    return W, factors
end
