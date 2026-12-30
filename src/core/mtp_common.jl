"""Shared MTP shift, clamp, and strata utilities."""

"""
    _complement_indices(n, test_idx) -> Vector{Int}

Sorted complement of `test_idx` in `1:n` computed via a bitmask (avoids the
hash-set overhead of `setdiff(1:n, test_idx)` on cross-fitting fold loops).
"""
function _complement_indices(n::Int, test_idx::AbstractVector{<:Integer})::Vector{Int}
    n <= 0 && return Int[]
    excluded = falses(n)
    n_excluded = 0
    @inbounds for i in test_idx
        if 1 <= i <= n && !excluded[i]
            excluded[i] = true
            n_excluded += 1
        end
    end
    out = Vector{Int}(undef, n - n_excluded)
    pos = 0
    @inbounds for i in 1:n
        if !excluded[i]
            pos += 1
            out[pos] = i
        end
    end
    return out
end

"""
    _expit_stable(x::Float64) -> Float64

Overflow-safe logistic function ``1 / (1 + e^{-x})``.
"""
@inline _expit_stable(x::Float64) = x >= 0 ? inv(1 + exp(-x)) : exp(x) / (1 + exp(x))

"""
    exposure_bounds(x, lower_q, upper_q) -> (L, U)

Empirical quantile bounds for the complete real-valued exposure vector `x` after `Float64` conversion:
`L = quantile(x, lower_q)`, `U = quantile(x, upper_q)`. Missing values must be handled before this call.
Used for clamping and shift diagnostics in LMTP grids.
"""
function exposure_bounds(x::AbstractVector{<:Real}, lower_q::Real, upper_q::Real)
    xv = collect(skipmissing(Float64.(x)))
    L = quantile(xv, lower_q)
    U = quantile(xv, upper_q)
    return L, U
end

"""
    clamp_exposure(a, L, U)

Elementwise `clamp` of `a` to `[L, U]` after `Float64` coercion; convenience alias for bounded natural exposure.
"""
clamp_exposure(a, L, U) = clamp.(Float64.(a), L, U)

"""
    shifted_exposure(a, delta, sd_a, L, U) -> Vector{Float64}

SD-unit shift policy (mediation / z-scale).
"""
function shifted_exposure(a, delta::Real, sd_a::Real, L::Real, U::Real)
    a = Float64.(a)
    return clamp.(a .+ delta * sd_a, L, U)
end

"""
    clamp_diagnostics(a, delta, sd_a, L, U) -> NamedTuple

Returns clamp proportion, severity, effective shift mean (SD-scaled shift).
"""
function clamp_diagnostics(a, delta::Real, sd_a::Real, L::Real, U::Real)
    a = Float64.(a)
    unclamped = a .+ delta * sd_a
    clamped = clamp.(unclamped, L, U)
    hit = (unclamped .< L) .| (unclamped .> U)
    clamp_rate = mean(hit)
    severity = mean(abs.(clamped .- unclamped))
    effective_shift = mean(clamped .- a)
    retention = isapprox(delta, 0; atol = 1e-12) ? 1.0 : effective_shift / (delta * sd_a)
    return (clamp = clamp_rate, severity = severity, effective_shift = effective_shift, shift_retention = retention)
end

"""
    additive_clamp_diagnostics(a, requested_shift, L, U) -> NamedTuple

Clamp diagnostics for additive (z/raw) shift policies used by LMTP grids.
Matches R `.effective_shift`: shift raw `a`, then clamp (not clamp-then-shift).
"""
function additive_clamp_diagnostics(a, requested_shift::Real, L::Real, U::Real)
    a = Float64.(a)
    a_nat = clamp.(a, L, U)
    if !isfinite(requested_shift) || isapprox(requested_shift, 0; atol = 1e-12)
        return (clamp = 0.0, severity = 0.0, effective_shift = 0.0, shift_retention = 1.0)
    end
    unclamped = a .+ requested_shift
    clamped = clamp.(unclamped, L, U)
    hit = (unclamped .< L) .| (unclamped .> U)
    clamp_rate = mean(hit)
    severity = mean(abs.(clamped .- unclamped))
    effective_shift = mean(clamped .- a_nat)
    retention = effective_shift / requested_shift
    return (clamp = clamp_rate, severity = severity, effective_shift = effective_shift, shift_retention = retention)
end

"""
    targeting_weight_from_clamp(clamp_rate; soft=0.25, hard=0.75) -> Float64

Down-weight TMLE fluctuation when clamping is severe (hybrid g-comp / TMLE).
"""
function targeting_weight_from_clamp(clamp_rate::Real; soft::Real = 0.50, hard::Real = 0.95)
    c = Float64(clamp_rate)
    c <= soft && return 1.0
    c >= hard && return 0.0
    return (hard - c) / (hard - soft)
end

"""
    make_analysis_strata(df, stratify_by) -> DataFrame

Add `STRAT` column; `nothing` → single `full_population` stratum.
"""
function make_analysis_strata(df::DataFrame, stratify_by)
    out = copy(df)
    if stratify_by === nothing
        out.STRAT = fill("full_population", nrow(out))
        return out
    end
    col = string(stratify_by)
    col in names(out) || error("Stratify column $col not in data")
    out.STRAT = string.(out[!, col])
    return out
end

"""
    crossfit_indices(n, folds, rng; cluster=nothing) -> Vector{Vector{Int}}

`cluster === nothing`: pseudo-random permutation into `folds` (minimum 2) nearly equal-sized index groups.

`cluster` given: assign whole clusters to folds (at least two distinct cluster ids required); balances fold sizes by
greedily placing sorted-by-size cluster index lists into the currently smallest fold. Test indices for one fold are
each returned vector; training rows are the complement across folds.
"""
function crossfit_indices(
    n::Int,
    folds::Int,
    rng::AbstractRNG;
    cluster::Union{Nothing, AbstractVector} = nothing,
)
    requested_folds = max(2, folds)
    if cluster === nothing
        perm = randperm(rng, n)
        fold_id = mod.(perm .- 1, requested_folds) .+ 1
        return [findall(==(k), fold_id) for k in 1:requested_folds]
    end
    length(cluster) == n || throw(ArgumentError("cluster length must match n"))
    groups = Dict{Any, Vector{Int}}()
    for i in 1:n
        push!(get!(groups, cluster[i], Int[]), i)
    end
    length(groups) >= 2 || throw(ArgumentError(
        "cluster-aware cross-fitting requires at least two clusters",
    ))
    n_folds = min(requested_folds, length(groups))
    group_values = collect(values(groups))
    shuffle!(rng, group_values)
    sort!(group_values; by = length, rev = true, alg = MergeSort)
    fold_sets = [Int[] for _ in 1:n_folds]
    fold_sizes = zeros(Int, n_folds)
    for idx in group_values
        fold = argmin(fold_sizes)
        append!(fold_sets[fold], idx)
        fold_sizes[fold] += length(idx)
    end
    return fold_sets
end

"""
    wald_ci(est, se; alpha=0.05) -> (lwr, upr)

Normal-approximation equal-tailed interval `est ± z_{1-α/2} * se` with `z` from the standard normal.
"""
function wald_ci(est::Real, se::Real; alpha = 0.05)
    z = quantile(Normal(0, 1), 1 - alpha / 2)
    return est - z * se, est + z * se
end

"""
    _logit_wald_ci(est, se; alpha=0.05) -> (lwr, upr)

Delta-method Wald confidence interval on the logit scale for bounded
``[0, 1]`` probability estimands: ``\\operatorname{logit}(p) \\pm
z_{1-\\alpha/2} \\, \\mathrm{se} / (p(1 - p))``, mapped back via
`_expit_stable`. Falls back to `wald_ci(est, se; alpha)` clipped to `[0, 1]`
when `est <= 0`, `est >= 1`, or `se == 0`.
"""
function _logit_wald_ci(est::Real, se::Real; alpha = 0.05)
    p = Float64(est)
    s = Float64(se)
    (!isfinite(p) || !isfinite(s) || s < 0.0) && return (NaN, NaN)
    if p <= 0.0 || p >= 1.0 || s == 0.0
        lo, hi = wald_ci(p, s; alpha = alpha)
        return clamp(lo, 0.0, 1.0), clamp(hi, 0.0, 1.0)
    end
    z = quantile(Normal(0, 1), 1 - alpha / 2)
    η = log(p) - log1p(-p)
    se_η = s / (p * (1.0 - p))
    return _expit_stable(η - z * se_η), _expit_stable(η + z * se_η)
end

using Distributions: Normal

"""
    robust_residual_sd(resid) -> Float64

Scale estimate: max of sample SD and MAD-based σ (Gaussian consistency factor).
"""
function robust_residual_sd(resid::AbstractVector{<:Real})
    r = Float64.(resid)
    isempty(r) && return 1e-6
    σ_sd = std(r)
    med = median(r)
    σ_mad = 1.4826 * median(abs.(r .- med))
    return max(σ_sd, σ_mad, 1e-6)
end

"""
    truncate_weights(H; trunc=10, q_lo=0.01, q_hi=0.99) -> Vector{Float64}

Adaptive truncation: clamp to the intersection of a hard cap and empirical quantiles.
"""
function truncate_weights(
    H::AbstractVector{<:Real};
    trunc::Real = 10.0,
    q_lo::Real = 0.01,
    q_hi::Real = 0.99,
)
    h = Float64.(H)
    lo, hi = _truncation_bounds(h; trunc = trunc, q_lo = q_lo, q_hi = q_hi)
    return clamp.(h, lo, hi)
end

"""
    _truncation_bounds(h; trunc, q_lo=0.01, q_hi=0.99) -> (lo, hi)

Clamp limits used by `truncate_weights`: the intersection of `[1/trunc, trunc]`
with the empirical `q_lo` / `q_hi` quantiles of `h`, falling back to the hard cap when
`h` has fewer than four entries or the intersection is empty.
"""
function _truncation_bounds(
    h::AbstractVector{<:Real};
    trunc::Real,
    q_lo::Real = 0.01,
    q_hi::Real = 0.99,
)
    fallback = (1 / trunc, Float64(trunc))
    length(h) < 4 && return fallback
    lo = max(quantile(h, q_lo), 1 / trunc)
    hi = min(quantile(h, q_hi), trunc)
    return lo > hi ? fallback : (lo, hi)
end

"""
    stabilize_weights(H) -> Vector{Float64}

Rescale so `mean(H) == 1` (stabilised IPTW / density-ratio weights).
"""
function stabilize_weights(H::AbstractVector{<:Real})
    h = Float64.(H)
    m = mean(h)
    m <= 1e-12 && return h
    return h ./ m
end

"""
    prepare_clever_covariate(H; trunc=10, stabilize=true) -> Vector{Float64}

Truncate, optionally stabilise, then re-truncate so weights stay in `[1/trunc, trunc]`.
"""
function prepare_clever_covariate(
    H::AbstractVector{<:Real};
    trunc::Real = 10.0,
    stabilize::Bool = true,
)
    h = truncate_weights(H; trunc = trunc)
    if stabilize
        h = stabilize_weights(h)
        h = truncate_weights(h; trunc = trunc)
    end
    return h
end

"""
    requested_shift(delta, a, stratum_mask, shift_scale) -> Float64

Map grid `delta` to realised shift (R `mtp_requested_shift`).
"""
function requested_shift(
    delta::Real,
    a::AbstractVector{<:Real},
    stratum_mask::BitVector,
    shift_scale::String,
)
    shift_scale in ("z", "raw") && return Float64(delta)
    if shift_scale == "global_sd"
        s = std(Float64.(a))
    elseif shift_scale == "stratum_sd"
        sa = Float64.(a)[stratum_mask]
        s = std(sa)
    else
        error("Unknown shift_scale: $shift_scale")
    end
    (!isfinite(s) || s <= 0) && return NaN
    return Float64(delta) * s
end

"""
    support_diagnostics(df, trt, stratum, stratify_by, lower_q, upper_q, delta, shift_scale; kwargs...) -> NamedTuple

Per-stratum shift support for MTP grids: restricts to rows with `df[!, stratum_col] == stratum`, computes
`requested_shift` from `delta` and `shift_scale` (`z`/`raw` pass `delta` through; `global_sd` / `stratum_sd` scale),
compares unclamped vs quantile-clamped shifted exposure, and returns `requested_shift`, clamp proportions, effective
shift mean, retention `eff_mean / req`, `support_status` (`ok`, `weak_support`, `unsupported_shift`), counts and `L`, `U`.

Keyword guards: `min_stratum_n`, `max_stratum_clamp_prop`, `min_shift_retention` (see body for thresholds).
"""
function support_diagnostics(
    df::DataFrame,
    trt::Symbol,
    stratum::AbstractString,
    stratify_by,
    lower_q::Real,
    upper_q::Real,
    delta::Real,
    shift_scale::String;
    min_stratum_n::Int = 10,
    max_stratum_clamp_prop::Real = 0.25,
    min_shift_retention::Real = 0.5,
    stratum_col::Symbol = :STRAT,
)
    a = Float64.(df[!, trt])
    idx = BitVector(.!ismissing.(df[!, stratum_col]) .& (string.(df[!, stratum_col]) .== stratum))
    stratum_a = a[idx]
    L, U = exposure_bounds(a, lower_q, upper_q)
    req = requested_shift(delta, a, idx, shift_scale)
    shifted = copy(a)
    unclamped = copy(a)
    if isfinite(req)
        unclamped[idx] .= a[idx] .+ req
        shifted[idx] .= clamp.(unclamped[idx], L, U)
    end
    a_nat = clamp.(a, L, U)
    achieved = shifted[idx] .- a_nat[idx]
    req_nz = isfinite(req) && !isapprox(req, 0; atol = 1e-12)
    eff_mean = mean(achieved)
    retention = req_nz ? eff_mean / req : NaN
    stratum_clamp = any(idx) && isfinite(req) ? mean((unclamped[idx] .< L) .| (unclamped[idx] .> U)) : NaN
    global_clamp = isfinite(req) ? mean((unclamped .< L) .| (unclamped .> U)) : NaN
    stratum_n = sum(idx)
    valid = stratum_n >= 2 && std(stratum_a) > 0
    support_status = "ok"
    if !valid ||
       (!isnan(stratum_clamp) && stratum_clamp >= 0.75) ||
       (req_nz && (!isfinite(retention) || abs(retention) < 0.10))
        support_status = "unsupported_shift"
    elseif stratum_n < min_stratum_n ||
           (!isnan(stratum_clamp) && stratum_clamp > max_stratum_clamp_prop) ||
           (req_nz && isfinite(retention) && abs(retention) < min_shift_retention)
        support_status = "weak_support"
    end
    return (
        requested_shift = req,
        stratum_clamp_prop = stratum_clamp,
        global_clamp_prop = global_clamp,
        effective_shift_mean = eff_mean,
        shift_retention = retention,
        support_status = support_status,
        pi_s = mean(idx),
        stratum_n = stratum_n,
        L = L,
        U = U,
    )
end

"""
    get_target_strata(df; stratum_col=:STRAT) -> Vector{String}

Sorted unique string levels of the stratification column (typically `STRAT` from `make_analysis_strata`).
"""
function get_target_strata(df::DataFrame; stratum_col::Symbol = :STRAT)
    return sort(unique(string.(df[!, stratum_col])))
end
