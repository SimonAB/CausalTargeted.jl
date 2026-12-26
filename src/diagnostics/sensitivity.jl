"""Sensitivity helpers and partial-identification bounds for causal estimates.

Provides:
- Tipping-point bias factors and partial-*R*² omitted-confounder calibration
  (Cinelli–Hazlett-inspired scalars) for small-*n* continuous MTP estimates.
- Nonparametric Marginal Sensitivity Model (``\\Lambda``-bounds) on the ATE via
  Dorn & Guo (2023) quantile balancing (Tan 2006; Kallus & Zhou 2021).
- Rosenbaum (2002) Wilcoxon signed-rank ``\\Gamma``-bounds for matched pairs.
- Manski (1990, 1997) worst-case and monotone-treatment-response (MTR)
  partial-identification bounds.

# References

- Cinelli & Hazlett (2020), *JRSS-B* — partial *R*² / robustness-value OVB framework
- VanderWeele & Ding (2017) — E-value (complementary reporting tool)
- Tan (2006), *Biometrika* — marginal sensitivity model
- Kallus & Zhou (2021), *Management Science* — minimax sensitivity bounds
- Dorn & Guo (2023), *JASA*, DOI `10.1080/01621459.2022.2126362` — sharp MSM via quantile balancing
- Imbens & Manski (2004), *Econometrica* — confidence intervals for partially identified parameters
- Rosenbaum (2002), *Observational Studies* (2nd ed.) — classical observational sensitivity analysis
- Manski (1990), *American Economic Review* — nonparametric bounds on treatment effects
- Manski (1997), *Econometrica* — monotone treatment response bounds
"""

"""
    tipping_point_bias(est, se; alpha=0.05) -> NamedTuple

Smallest additive bias that would move a Wald CI to include zero (sign flip /
nullification). Returns `bias_needed`, `est`, `se`, `z_crit`, `ci_excludes_zero`.
"""
function tipping_point_bias(est::Real, se::Real; alpha::Real = 0.05)
    e = Float64(est)
    s = Float64(se)
    (!isfinite(e) || !isfinite(s) || s <= 0) && return (
        bias_needed = NaN, est = e, se = s, z_crit = NaN, ci_excludes_zero = false,
    )
    z = quantile(Normal(), 1 - alpha / 2)
    lwr, upr = e - z * s, e + z * s
    excludes = (lwr > 0 && upr > 0) || (lwr < 0 && upr < 0)
    # Distance from estimate to nearest CI edge that hits 0, or to 0 if already includes 0
    if !excludes
        bias_needed = 0.0
    else
        # Bias that shifts the nearer CI bound onto 0
        bias_needed = e > 0 ? lwr : -upr
        bias_needed = abs(bias_needed)
    end
    return (
        bias_needed = bias_needed,
        est = e,
        se = s,
        z_crit = z,
        ci_excludes_zero = excludes,
    )
end

"""
    bias_to_null(est, se; alpha=0.05) -> NamedTuple

Alias for [`tipping_point_bias`](@ref): smallest additive bias that would move
a Wald CI to include zero (sign flip / nullification).
"""
bias_to_null(est::Real, se::Real; alpha::Real = 0.05) =
    tipping_point_bias(est, se; alpha = alpha)

"""
    partial_r2_calibration(est, se; r2_du=0.01, r2_yu=0.01, n=100, df_adjust=1, df=nothing, n_clusters=nothing) -> NamedTuple

Approximate relative bias from an omitted confounder with partial *R*² with
treatment (`r2_du`) and outcome (`r2_yu`), following the spirit of Cinelli &
Hazlett (2020). Returns `adjusted_est`, `bias`, `rel_bias`, `r2_du`, `r2_yu`, `df`.

For cluster-randomised designs, pass `n_clusters` to use
`df = max(n_clusters - df_adjust - 1, 1)` instead of row-level `n - df_adjust - 1`,
or supply `df` directly.

Assumptions are strong (linear / residualised); treat as a calibration dial.
"""
function partial_r2_calibration(
    est::Real,
    se::Real;
    r2_du::Real = 0.01,
    r2_yu::Real = 0.01,
    n::Integer = 100,
    df_adjust::Integer = 1,
    df::Union{Nothing, Real} = nothing,
    n_clusters::Union{Nothing, Integer} = nothing,
)
    e = Float64(est)
    s = Float64(se)
    eff_df = if df !== nothing
        df_val = Float64(df)
        (isfinite(df_val) && df_val > 0.0) || throw(ArgumentError("df must be positive and finite; got $df"))
        df_val
    elseif n_clusters !== nothing
        nc = Int(n_clusters)
        nc >= 1 || throw(ArgumentError("n_clusters must be ≥ 1; got $n_clusters"))
        Float64(max(nc - Int(df_adjust) - 1, 1))
    else
        Float64(max(Int(n) - Int(df_adjust) - 1, 1))
    end
    (!isfinite(e) || !isfinite(s) || s <= 0) && return (
        adjusted_est = NaN, bias = NaN, rel_bias = NaN,
        r2_du = Float64(r2_du), r2_yu = Float64(r2_yu), df = eff_df,
    )
    # Cinelli & Hazlett (2020) Theorem 1 / eq. (15):
    # |bias| = sqrt(r2_yu * r2_du / (1 - r2_du)) * se * sqrt(df)
    r_d = clamp(Float64(r2_du), 0.0, 0.999)
    r_y = clamp(Float64(r2_yu), 0.0, 0.999)
    bf = sqrt((r_y * r_d) / (1.0 - r_d))
    bias = sign(e) * bf * s * sqrt(eff_df)
    adj = e - bias
    return (
        adjusted_est = adj,
        bias = bias,
        rel_bias = abs(e) > 1e-12 ? abs(bias / e) : NaN,
        r2_du = r_d,
        r2_yu = r_y,
        df = eff_df,
    )
end

"""
    sensitivity_report(est, se; n, alpha, r2_grid, df_adjust, df, n_clusters) -> DataFrame

One-row tipping point plus a small grid of partial-*R*² calibrations.
"""
function sensitivity_report(
    est::Real,
    se::Real;
    n::Integer = 100,
    alpha::Real = 0.05,
    r2_grid = [0.01, 0.05, 0.10],
    df_adjust::Integer = 1,
    df::Union{Nothing, Real} = nothing,
    n_clusters::Union{Nothing, Integer} = nothing,
)
    tip = tipping_point_bias(est, se; alpha = alpha)
    rows = Dict{String, Any}[]
    push!(rows, Dict(
        "kind" => "tipping_point",
        "est" => tip.est,
        "se" => tip.se,
        "bias_needed" => tip.bias_needed,
        "ci_excludes_zero" => tip.ci_excludes_zero,
        "adjusted_est" => tip.est,
        "r2_du" => missing,
        "r2_yu" => missing,
        "rel_bias" => missing,
    ))
    for r2 in r2_grid
        cal = partial_r2_calibration(
            est, se;
            r2_du = r2, r2_yu = r2, n = n, df_adjust = df_adjust,
            df = df, n_clusters = n_clusters,
        )
        push!(rows, Dict(
            "kind" => "partial_r2",
            "est" => Float64(est),
            "se" => Float64(se),
            "bias_needed" => missing,
            "ci_excludes_zero" => tip.ci_excludes_zero,
            "adjusted_est" => cal.adjusted_est,
            "r2_du" => cal.r2_du,
            "r2_yu" => cal.r2_yu,
            "rel_bias" => cal.rel_bias,
        ))
    end
    return DataFrame(rows)
end

"""
    sensitivity_markdown(report::DataFrame; title) -> String
"""
function sensitivity_markdown(
    report::DataFrame;
    title::AbstractString = "Sensitivity (tipping point / partial R²)",
)
    io = IOBuffer()
    println(io, "# $title\n")
    tip = report[string.(report.kind) .== "tipping_point", :]
    if nrow(tip) > 0
        r = tip[1, :]
        println(io, "- Estimate: ", round(Float64(r.est); digits = 4))
        println(io, "- SE: ", round(Float64(r.se); digits = 4))
        println(io, "- CI excludes zero: ", r.ci_excludes_zero)
        println(io, "- Bias needed to nullify: ", round(Float64(coalesce(r.bias_needed, NaN)); digits = 4))
        println(io)
    end
    cal = report[string.(report.kind) .== "partial_r2", :]
    if nrow(cal) > 0
        println(io, "| R² (du=yu) | adjusted est | |bias|/|est| |")
        println(io, "|------------|--------------|-------------|")
        for r in eachrow(cal)
            println(io, "| ", r.r2_du, " | ",
                round(Float64(r.adjusted_est); digits = 4), " | ",
                round(Float64(coalesce(r.rel_bias, NaN)); digits = 3), " |")
        end
    end
    return String(take!(io))
end

# ---------------------------------------------------------------------------
# Marginal Sensitivity Model (Dorn & Guo 2023), Rosenbaum Γ-bounds, Manski bounds
# ---------------------------------------------------------------------------

function _validate_binary_treatment(a::AbstractVector)
    n = length(a)
    n > 0 || throw(ArgumentError("Treatment vector `a` must be non-empty."))
    a_bool = Vector{Bool}(undef, n)
    has_one = false
    has_zero = false
    @inbounds for i in 1:n
        ai = a[i]
        (ai === missing || !(ai == 0 || ai == 1)) && throw(ArgumentError(
            "Treatment vector `a` must contain only binary values 0/1 (or false/true).",
        ))
        is_one = (ai == 1)
        a_bool[i] = is_one
        has_one |= is_one
        has_zero |= !is_one
    end
    (has_one && has_zero) || throw(ArgumentError(
        "Treatment vector `a` must contain both treated (1) and control (0) observations.",
    ))
    return a_bool
end

@inline function _pinball_loss(u::Float64, tau::Float64)
    return u * (tau - ifelse(u <= 0.0, 1.0, 0.0))
end

function _msm_weighted_quantile(
    v::AbstractVector{Float64},
    w::AbstractVector{Float64},
    tau::Float64,
)
    isempty(v) && return 0.0
    total_w = sum(w)
    total_w <= 0.0 && return Float64(quantile(v, tau))
    perm = sortperm(v)
    target = tau * total_w
    cum_w = 0.0
    @inbounds for idx in perm
        cum_w += w[idx]
        if cum_w >= target
            return v[idx]
        end
    end
    return v[perm[end]]
end

function _imbens_manski_critical_value(
    delta::Float64,
    se_lower::Float64,
    se_upper::Float64,
    level::Float64,
)
    alpha = 1.0 - level
    z_two = quantile(Normal(), 1.0 - alpha / 2.0)
    se_max = max(se_lower, se_upper)
    (se_max <= 0.0 || delta <= 0.0) && return z_two
    ratio = delta / se_max
    z_one = quantile(Normal(), 1.0 - alpha)
    lo = max(0.0, z_one)
    hi = z_two
    hi <= lo && return z_two
    dist = Normal()
    # Solve Φ(c + Δ/se_max) - Φ(-c) = 1 - α via bisection (Imbens & Manski 2004).
    for _ in 1:64
        mid = 0.5 * (lo + hi)
        cov = cdf(dist, mid + ratio) - cdf(dist, -mid)
        if cov < level
            lo = mid
        else
            hi = mid
        end
    end
    return 0.5 * (lo + hi)
end

function _crossfit_linear_residuals(
    X::AbstractMatrix{Float64},
    y::AbstractVector{Float64},
    idx::Vector{Int};
    n_folds::Int = 5,
)
    m = length(idx)
    p = size(X, 2)
    if m < max(20, 2 * p + 5)
        return Float64[y[i] for i in idx]
    end
    residuals = Vector{Float64}(undef, m)
    folds = min(n_folds, m)
    fold_ids = [mod1(k, folds) for k in 1:m]
    ridge = 1e-8 * Matrix{Float64}(I, p, p)
    for f in 1:folds
        tr_pos = findall(!=(f), fold_ids)
        te_pos = findall(==(f), fold_ids)
        tr_idx = idx[tr_pos]
        te_idx = idx[te_pos]
        X_tr = @view X[tr_idx, :]
        y_tr = @view y[tr_idx]
        beta = (X_tr' * X_tr + ridge) \ (X_tr' * y_tr)
        preds = (@view X[te_idx, :]) * beta
        @inbounds for (j, pos) in enumerate(te_pos)
            residuals[pos] = y[idx[pos]] - preds[j]
        end
    end
    return residuals
end

function _msm_arm_bounds(
    y::Vector{Float64},
    e_arm::Vector{Float64},
    r_arm::Vector{Float64},
    idx::Vector{Int},
    lambda::Float64,
    n_total::Int,
)
    inv_e = Float64[1.0 / e_arm[k] for k in eachindex(idx)]
    sum_inv_e = sum(inv_e)
    mu_unconf = sum(y[idx[k]] * inv_e[k] for k in eachindex(idx)) / sum_inv_e

    psi_upper = zeros(Float64, n_total)
    psi_lower = zeros(Float64, n_total)
    scale = n_total / sum_inv_e

    if lambda == 1.0
        @inbounds for (k, i) in enumerate(idx)
            val = scale * (y[i] - mu_unconf) * inv_e[k]
            psi_upper[i] = val
            psi_lower[i] = val
        end
        return (
            mu_lower = mu_unconf,
            mu_upper = mu_unconf,
            psi_lower = psi_lower,
            psi_upper = psi_upper,
        )
    end

    tau = lambda / (1.0 + lambda)
    one_minus_tau = 1.0 - tau
    kappa = lambda - 1.0 / lambda
    alpha = Float64[(1.0 - e_arm[k]) * inv_e[k] for k in eachindex(idx)]

    q_upper = _msm_weighted_quantile(r_arm, alpha, tau)
    q_lower = _msm_weighted_quantile(r_arm, alpha, one_minus_tau)

    adj_upper = 0.0
    adj_lower = 0.0
    loss_u = Vector{Float64}(undef, length(idx))
    loss_l = Vector{Float64}(undef, length(idx))
    @inbounds for k in eachindex(idx)
        lu = kappa * alpha[k] * _pinball_loss(r_arm[k] - q_upper, tau)
        ll = kappa * alpha[k] * _pinball_loss(r_arm[k] - q_lower, one_minus_tau)
        loss_u[k] = lu
        loss_l[k] = ll
        adj_upper += lu
        adj_lower += ll
    end

    mu_upper = mu_unconf + adj_upper / sum_inv_e
    mu_lower = mu_unconf - adj_lower / sum_inv_e

    @inbounds for (k, i) in enumerate(idx)
        psi_upper[i] = scale * ((y[i] - mu_upper) * inv_e[k] + loss_u[k])
        psi_lower[i] = scale * ((y[i] - mu_lower) * inv_e[k] - loss_l[k])
    end

    return (
        mu_lower = mu_lower,
        mu_upper = mu_upper,
        psi_lower = psi_lower,
        psi_upper = psi_upper,
    )
end

"""
    marginal_sensitivity_bounds(y, a, e_hat; lambdas=[1.0, 1.25, 1.5, 2.0], level=0.95, covariates=nothing, propensity_known=true) -> NamedTuple

Compute quantile-based outer bounds on the Average Treatment Effect
``\\mathbb{E}[Y^1 - Y^0]`` under the Marginal Sensitivity Model odds-ratio bound

```math
\\Lambda^{-1} \\le \\frac{e(X, U) / (1 - e(X, U))}{e(X) / (1 - e(X))} \\le \\Lambda
```

using a pooled weighted quantile at ``\\tau = \\Lambda / (1 + \\Lambda)``
(upper bound) and ``1 - \\tau`` (lower bound), with Hájek IPW normalisation.
Dorn & Guo (2023) give sharp population bounds using the conditional outcome
quantiles. The pooled approximation is sharp when its quantile model is correct.

At ``\\Lambda = 1.0``, `lower` and `upper` coincide exactly with the unconfounded
Hájek IPW ATE estimate. When `covariates` (a design matrix) is supplied, arm
outcomes are cross-fitted linear-residualised prior to quantile estimation while
preserving finite-sample monotonicity in ``\\Lambda``.

With known propensities and regular pooled quantiles, pointwise Imbens–Manski
intervals for the relaxed bounds use asymptotic score-based standard errors.
Set `propensity_known=false` for fitted propensities. Each row reports
`inference_status` as `:available`, `:unaccounted_propensity_fit`, or
`:unaccounted_outcome_fit`. The latter two statuses return `NaN` for standard
errors and limits, and `missing` for `ci_excludes_zero`. Outcome adjustment does
not enter the estimator at ``\\Lambda = 1``, so it does not gate uncertainty there.

Returns a `NamedTuple` with fields:
- `bounds`: vector of `NamedTuple`s containing the bounds, uncertainty fields, and `inference_status`
- `estimate`: unconfounded Hájek IPW ATE estimate (``\\Lambda = 1``)
- `tipping_lambda`: smallest tested ``\\Lambda`` whose bound interval `[lower, upper]` includes `0`, or `nothing`
- `ci_tipping_lambda`: smallest tested ``\\Lambda`` whose confidence interval `[ci_lower, ci_upper]` includes `0`, or `nothing`
- `level`: confidence level

# References

- Tan (2006), *Biometrika* 93(4), 901–914
- Kallus & Zhou (2021), *Management Science* 67(1), 401–421
- Dorn & Guo (2023), *JASA* 118(544), 2645–2657, DOI `10.1080/01621459.2022.2069572`
- Imbens & Manski (2004), *Econometrica* 72(6), 1845–1857
"""
function marginal_sensitivity_bounds(
    y::AbstractVector{<:Real},
    a::AbstractVector,
    e_hat::AbstractVector{<:Real};
    lambdas::AbstractVector{<:Real} = [1.0, 1.25, 1.5, 2.0],
    level::Real = 0.95,
    covariates::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    propensity_known::Bool = true,
)
    n = length(y)
    n > 0 || throw(ArgumentError("Outcome vector `y` must be non-empty."))
    length(a) == n || throw(ArgumentError(
        "Length mismatch: `length(y) == $n` but `length(a) == $(length(a))`.",
    ))
    length(e_hat) == n || throw(ArgumentError(
        "Length mismatch: `length(y) == $n` but `length(e_hat) == $(length(e_hat))`.",
    ))
    all(isfinite, y) || throw(ArgumentError("Outcome vector `y` must contain only finite values."))

    a_bool = _validate_binary_treatment(a)

    e_vec = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        ei = Float64(e_hat[i])
        (isfinite(ei) && 0.0 < ei < 1.0) || throw(ArgumentError(
            "Propensity scores `e_hat` must lie strictly in (0, 1); got e_hat[$i] = $ei.",
        ))
        e_vec[i] = ei
    end

    isempty(lambdas) && throw(ArgumentError("`lambdas` must be non-empty."))
    lam_sorted = sort!(Float64.(collect(lambdas)))
    for lam in lam_sorted
        (isfinite(lam) && lam >= 1.0) || throw(ArgumentError(
            "All sensitivity parameters `lambdas` must satisfy `lambda >= 1`; got $lam.",
        ))
    end

    lvl = Float64(level)
    (isfinite(lvl) && 0.0 < lvl < 1.0) || throw(ArgumentError(
        "`level` must lie strictly in (0, 1); got $level.",
    ))

    y_vec = Float64.(y)
    idx1 = findall(a_bool)
    idx0 = findall(!, a_bool)
    e1 = e_vec[idx1]
    e0 = Float64[1.0 - e_vec[i] for i in idx0]

    if covariates !== nothing
        size(covariates, 1) == n || throw(ArgumentError(
            "Covariate matrix row count ($(size(covariates, 1))) must match `length(y)` ($n).",
        ))
        X_mat = Float64.(covariates)
        r1 = _crossfit_linear_residuals(X_mat, y_vec, idx1)
        r0 = _crossfit_linear_residuals(X_mat, y_vec, idx0)
    else
        r1 = y_vec[idx1]
        r0 = y_vec[idx0]
    end

    unconf1 = _msm_arm_bounds(y_vec, e1, r1, idx1, 1.0, n)
    unconf0 = _msm_arm_bounds(y_vec, e0, r0, idx0, 1.0, n)
    ate_unconf = unconf1.mu_upper - unconf0.mu_lower

    denom = Float64(n * max(n - 1, 1))
    rows = NamedTuple[]
    sizehint!(rows, length(lam_sorted))

    for lam in lam_sorted
        b1 = lam == 1.0 ? unconf1 : _msm_arm_bounds(y_vec, e1, r1, idx1, lam, n)
        b0 = lam == 1.0 ? unconf0 : _msm_arm_bounds(y_vec, e0, r0, idx0, lam, n)

        lower = b1.mu_lower - b0.mu_upper
        upper = b1.mu_upper - b0.mu_lower

        inference_status = if !propensity_known
            :unaccounted_propensity_fit
        elseif covariates !== nothing && lam > 1.0
            :unaccounted_outcome_fit
        else
            :available
        end
        if inference_status === :available
            # The two arms have disjoint non-zero influence contributions.
            se_lower = sqrt((sum(abs2, b1.psi_lower) + sum(abs2, b0.psi_upper)) / denom)
            se_upper = sqrt((sum(abs2, b1.psi_upper) + sum(abs2, b0.psi_lower)) / denom)
            c_im = _imbens_manski_critical_value(upper - lower, se_lower, se_upper, lvl)
            ci_lower = lower - c_im * se_lower
            ci_upper = upper + c_im * se_upper
            ci_excludes_zero = (ci_lower > 0.0) || (ci_upper < 0.0)
        else
            se_lower = se_upper = ci_lower = ci_upper = NaN
            ci_excludes_zero = missing
        end

        excludes_zero = (lower > 0.0) || (upper < 0.0)

        push!(rows, (
            lambda = lam,
            lower = lower,
            upper = upper,
            ci_lower = ci_lower,
            ci_upper = ci_upper,
            se_lower = se_lower,
            se_upper = se_upper,
            excludes_zero = excludes_zero,
            ci_excludes_zero = ci_excludes_zero,
            inference_status = inference_status,
        ))
    end

    tip_idx = findfirst(r -> !r.excludes_zero, rows)
    ci_tip_idx = findfirst(r -> r.ci_excludes_zero === false, rows)

    return (
        bounds = rows,
        estimate = ate_unconf,
        tipping_lambda = tip_idx === nothing ? nothing : rows[tip_idx].lambda,
        ci_tipping_lambda = ci_tip_idx === nothing ? nothing : rows[ci_tip_idx].lambda,
        level = lvl,
    )
end

"""
    marginal_sensitivity_bounds(data::AbstractDataFrame, outcome::Symbol, treatment::Symbol, covariates::AbstractVector{Symbol}; lambdas=[1.0, 1.25, 1.5, 2.0], level=0.95, ps_clamp=(1e-6, 1.0 - 1e-6), adjust_outcome=true) -> NamedTuple

DataFrame convenience method that fits logistic propensity scores for `treatment`
on `covariates` using `GLM` and delegates to [`marginal_sensitivity_bounds`](@ref).
Returns point bounds with `:unaccounted_propensity_fit` status.
"""
function marginal_sensitivity_bounds(
    data::AbstractDataFrame,
    outcome::Symbol,
    treatment::Symbol,
    covariates::AbstractVector{Symbol};
    lambdas::AbstractVector{<:Real} = [1.0, 1.25, 1.5, 2.0],
    level::Real = 0.95,
    ps_clamp::Tuple{<:Real, <:Real} = (1e-6, 1.0 - 1e-6),
    adjust_outcome::Bool = true,
)
    cov_syms = collect(Symbol, covariates)
    _validate_requested_columns(data, vcat([outcome, treatment], cov_syms))
    n = nrow(data)
    n > 0 || throw(ArgumentError("Input DataFrame `data` must have at least one row."))

    y_col = data[!, outcome]
    a_col = data[!, treatment]
    any(ismissing, y_col) && throw(ArgumentError(
        "Outcome column :$outcome contains missing values.",
    ))
    any(ismissing, a_col) && throw(ArgumentError(
        "Treatment column :$treatment contains missing values.",
    ))

    y_vec = Float64.(y_col)
    a_bool = _validate_binary_treatment(a_col)
    ps_lo = Float64(ps_clamp[1])
    ps_hi = Float64(ps_clamp[2])
    (0.0 < ps_lo < ps_hi < 1.0) || throw(ArgumentError(
        "`ps_clamp` must satisfy `0 < ps_lo < ps_hi < 1`; got $ps_clamp.",
    ))

    if isempty(cov_syms)
        p_mean = clamp(mean(Float64.(a_bool)), ps_lo, ps_hi)
        e_hat = fill(p_mean, n)
        X_mat = nothing
    else
        X_mat = covariate_design_matrix(data, cov_syms)
        a_num = Float64.(a_bool)
        e_raw = try
            m = GLM.glm(X_mat, a_num, Binomial(), LogitLink(); dropcollinear = true)
            Float64.(GLM.predict(m))
        catch
            coef = _fit_weighted_binomial_glm(X_mat, a_num, ones(Float64, n))
            _predict_canonical_glm(X_mat, coef, :binomial)
        end
        e_hat = clamp.(e_raw, ps_lo, ps_hi)
    end

    return marginal_sensitivity_bounds(
        y_vec,
        a_bool,
        e_hat;
        lambdas = lambdas,
        level = level,
        covariates = adjust_outcome ? X_mat : nothing,
        propensity_known = false,
    )
end

function _average_ranks(x::AbstractVector{Float64})
    m = length(x)
    ranks = Vector{Float64}(undef, m)
    m == 0 && return ranks
    perm = sortperm(x)
    i = 1
    while i <= m
        j = i
        xi = x[perm[i]]
        while j < m && x[perm[j + 1]] == xi
            j += 1
        end
        avg_rank = 0.5 * (i + j)
        @inbounds for k in i:j
            ranks[perm[k]] = avg_rank
        end
        i = j + 1
    end
    return ranks
end

"""
    rosenbaum_gamma_bounds(treated::AbstractVector{<:Real}, control::AbstractVector{<:Real}; gammas=[1.0, 1.25, 1.5, 2.0], alpha=0.05) -> NamedTuple

Compute Rosenbaum (2002) Wilcoxon signed-rank upper and lower one-sided
``p``-value bounds for matched pairs under hidden-bias odds bound ``\\Gamma \\ge 1``.

For paired differences ``d_i = \\text{treated}_i - \\text{control}_i`` (discarding
exact zero differences), computes ``T^+ = \\sum_i \\operatorname{rank}(|d_i|) \\mathbb{1}(d_i > 0)``
and uses the normal approximation with ``p^+ = \\Gamma / (1 + \\Gamma)`` and
``p^- = 1 / (1 + \\Gamma)``. At ``\\Gamma = 1.0``, `p_lower` and `p_upper`
collapse to the standard one-sided Wilcoxon signed-rank ``p``-value.

Returns a `NamedTuple` with `bounds` (vector of `(gamma, p_lower, p_upper, z_lower, z_upper)`),
`t_plus`, `n_pairs`, `n_nonzero`, and `tipping_gamma` (smallest tested ``\\Gamma`` with
`p_upper >= alpha`, or `nothing`).

# References

- Rosenbaum (2002), *Observational Studies* (2nd ed.), Springer, Section 4.3
"""
function rosenbaum_gamma_bounds(
    treated::AbstractVector{<:Real},
    control::AbstractVector{<:Real};
    gammas::AbstractVector{<:Real} = [1.0, 1.25, 1.5, 2.0],
    alpha::Real = 0.05,
)
    n = length(treated)
    n > 0 || throw(ArgumentError("`treated` and `control` must be non-empty."))
    length(control) == n || throw(ArgumentError(
        "Length mismatch: `length(treated) == $n` but `length(control) == $(length(control))`.",
    ))
    all(isfinite, treated) || throw(ArgumentError("`treated` must contain only finite values."))
    all(isfinite, control) || throw(ArgumentError("`control` must contain only finite values."))

    isempty(gammas) && throw(ArgumentError("`gammas` must be non-empty."))
    gamma_sorted = sort!(Float64.(collect(gammas)))
    for g in gamma_sorted
        (isfinite(g) && g >= 1.0) || throw(ArgumentError(
            "All sensitivity parameters `gammas` must satisfy `gamma >= 1`; got $g.",
        ))
    end

    alp = Float64(alpha)
    (isfinite(alp) && 0.0 < alp < 1.0) || throw(ArgumentError(
        "`alpha` must lie strictly in (0, 1); got $alpha.",
    ))

    d = Float64.(treated) .- Float64.(control)
    nz = findall(!=(0.0), d)
    n_nz = length(nz)

    norm_dist = Normal()
    rows = NamedTuple[]
    sizehint!(rows, length(gamma_sorted))

    if n_nz == 0
        t_plus = 0.0
        for g in gamma_sorted
            push!(rows, (
                gamma = g,
                p_lower = 0.5,
                p_upper = 0.5,
                z_lower = 0.0,
                z_upper = 0.0,
            ))
        end
    else
        abs_d = Float64[abs(d[i]) for i in nz]
        ranks = _average_ranks(abs_d)
        t_plus = 0.0
        @inbounds for k in eachindex(nz)
            if d[nz[k]] > 0.0
                t_plus += ranks[k]
            end
        end
        r1 = sum(ranks)
        r2 = sum(abs2, ranks)

        for g in gamma_sorted
            p_plus = g / (1.0 + g)
            p_minus = 1.0 / (1.0 + g)
            mu_upper = p_plus * r1
            mu_lower = p_minus * r1
            sd = sqrt(p_plus * p_minus * r2)
            z_upper = (t_plus - mu_upper) / sd
            z_lower = (t_plus - mu_lower) / sd
            p_upper = ccdf(norm_dist, z_upper)
            p_lower = ccdf(norm_dist, z_lower)
            push!(rows, (
                gamma = g,
                p_lower = p_lower,
                p_upper = p_upper,
                z_lower = z_lower,
                z_upper = z_upper,
            ))
        end
    end

    tip_idx = findfirst(r -> r.p_upper >= alp, rows)

    return (
        bounds = rows,
        t_plus = t_plus,
        n_pairs = n,
        n_nonzero = n_nz,
        tipping_gamma = tip_idx === nothing ? nothing : rows[tip_idx].gamma,
    )
end

"""
    manski_bounds(y::AbstractVector{<:Real}, a::AbstractVector; y_min=minimum(y), y_max=maximum(y), mtr::Symbol=:none) -> NamedTuple

Compute Manski (1990) worst-case no-assumption partial-identification bounds
on the Average Treatment Effect ``\\mathbb{E}[Y^1 - Y^0]`` for binary treatment
``A \\in \\{0, 1\\}`` and bounded outcome ``Y \\in [y_{\\min}, y_{\\max}]``, with
optional Monotone Treatment Response (Manski 1997) assumptions:

- `mtr = :none`: no structural assumptions beyond ``Y^0, Y^1 \\in [y_{\\min}, y_{\\max}]``
- `mtr = :nonnegative`: ``Y^1 \\ge Y^0`` almost surely (tightens lower ATE bound to `0.0`)
- `mtr = :nonpositive`: ``Y^1 \\le Y^0`` almost surely (tightens upper ATE bound to `0.0`)

Returns a `NamedTuple` with `lower`, `upper`, `width`, `ey1_bounds`, `ey0_bounds`,
`p_treated`, `y_min`, `y_max`, and `mtr`.

# References

- Manski (1990), *American Economic Review* 80(2), 319–323
- Manski (1997), *Econometrica* 65(6), 1311–1334
"""
function manski_bounds(
    y::AbstractVector{<:Real},
    a::AbstractVector;
    y_min::Real = isempty(y) ? 0.0 : minimum(y),
    y_max::Real = isempty(y) ? 0.0 : maximum(y),
    mtr::Symbol = :none,
)
    n = length(y)
    n > 0 || throw(ArgumentError("Outcome vector `y` must be non-empty."))
    length(a) == n || throw(ArgumentError(
        "Length mismatch: `length(y) == $n` but `length(a) == $(length(a))`.",
    ))
    all(isfinite, y) || throw(ArgumentError("Outcome vector `y` must contain only finite values."))

    a_bool = _validate_binary_treatment(a)

    ymin = Float64(y_min)
    ymax = Float64(y_max)
    (isfinite(ymin) && isfinite(ymax)) || throw(ArgumentError(
        "`y_min` and `y_max` must be finite.",
    ))
    ymin <= ymax || throw(ArgumentError(
        "Invalid outcome bounds: `y_min` ($ymin) must be <= `y_max` ($ymax).",
    ))

    y_vec = Float64.(y)
    obs_min, obs_max = extrema(y_vec)
    (obs_min >= ymin && obs_max <= ymax) || throw(ArgumentError(
        "Observed outcomes [$obs_min, $obs_max] must lie within [y_min, y_max] = [$ymin, $ymax].",
    ))

    mtr in (:none, :nonnegative, :nonpositive) || throw(ArgumentError(
        "Unknown `mtr = $(repr(mtr))`; expected :none, :nonnegative, or :nonpositive.",
    ))

    n1 = count(a_bool)
    n0 = n - n1
    p1 = n1 / n
    p0 = n0 / n

    sum1 = 0.0
    sum0 = 0.0
    @inbounds for i in 1:n
        if a_bool[i]
            sum1 += y_vec[i]
        else
            sum0 += y_vec[i]
        end
    end
    ybar1 = sum1 / n1
    ybar0 = sum0 / n0
    ybar_all = (sum1 + sum0) / n

    ey1_lower_none = p1 * ybar1 + p0 * ymin
    ey1_upper_none = p1 * ybar1 + p0 * ymax
    ey0_lower_none = p0 * ybar0 + p1 * ymin
    ey0_upper_none = p0 * ybar0 + p1 * ymax

    if mtr === :none
        ey1_bounds = (lower = ey1_lower_none, upper = ey1_upper_none)
        ey0_bounds = (lower = ey0_lower_none, upper = ey0_upper_none)
        ate_lower = ey1_lower_none - ey0_upper_none
        ate_upper = ey1_upper_none - ey0_lower_none
    elseif mtr === :nonnegative
        ey1_bounds = (lower = ybar_all, upper = ey1_upper_none)
        ey0_bounds = (lower = ey0_lower_none, upper = ybar_all)
        ate_lower = 0.0
        ate_upper = ey1_upper_none - ey0_lower_none
    else # :nonpositive
        ey1_bounds = (lower = ey1_lower_none, upper = ybar_all)
        ey0_bounds = (lower = ybar_all, upper = ey0_upper_none)
        ate_lower = ey1_lower_none - ey0_upper_none
        ate_upper = 0.0
    end

    return (
        lower = ate_lower,
        upper = ate_upper,
        width = ate_upper - ate_lower,
        ey1_bounds = ey1_bounds,
        ey0_bounds = ey0_bounds,
        p_treated = p1,
        y_min = ymin,
        y_max = ymax,
        mtr = mtr,
    )
end
