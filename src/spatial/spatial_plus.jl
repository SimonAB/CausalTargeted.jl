# SPDX-License-Identifier: MIT

"""
Spatial+ / cross-fitted spatial double-ML estimator for causal effects under
smooth unmeasured spatial confounding, plus spatial-scale diagnostics and a
synthetic spatial-confounding DGP.

Primary references:
- Dupont, E., Wood, S. N., & Augustin, N. H. (2022). Spatial+: a novel approach
  to spatial confounding. *Biometrics*, 78(4), 1279–1290. doi:10.1111/biom.13656
- Gilbert, B., Datta, A., Casey, J. A., & Ogburn, E. L. (2025). A causal inference
  framework for spatial confounding. *Journal of the American Statistical Association*.
  doi:10.1080/01621459.2025.2454215
- Chernozhukov, V., Chetverikov, D., Demirer, M., et al. (2018). Double/debiased
  machine learning for treatment and structural parameters. *The Econometrics Journal*,
  21(1), C1–C68. doi:10.1111/ectj.12097
- Conley, T. G. (1999). GMM estimation with cross sectional dependence.
  *Journal of Econometrics*, 92(1), 1–45. doi:10.1016/S0304-4076(98)00084-0
"""

"""
    SpatialConfoundingDiagnostics

Spatial-scale separation diagnostics for a treatment–outcome pair observed at
spatial coordinates:

- `morans_i_exposure`, `morans_i_outcome`, `morans_i_exposure_resid`: Moran's ``I``
  of raw exposure, raw outcome, and spatially residualised exposure.
- `r2_exposure_space`: fraction of exposure variance explained by the spatial smooth.
- `spatial_overlap_status`: `:good` (``R^2 < 0.85``), `:weak` (``0.85 \\le R^2 < 0.98``),
  or `:collinear` (``R^2 \\ge 0.98``, warning that exposure lacks fine-scale variation
  separable from smooth spatial confounding).
"""
struct SpatialConfoundingDiagnostics
    morans_i_exposure::Float64
    morans_i_outcome::Float64
    morans_i_exposure_resid::Float64
    r2_exposure_space::Float64
    spatial_overlap_status::Symbol
    n_knots::Int
    bandwidth::Float64
end

"""
    SpatialPlusResult

Result of [`run_spatial_plus`](@ref), reporting the cross-fitted Spatial+ /
Robinson double-ML effect estimate, Conley spatial HAC standard error (`se`)
and i.i.d. EIF standard error (`se_iid`), confidence interval, influence
function (`ic`), and [`SpatialConfoundingDiagnostics`](@ref).
"""
struct SpatialPlusResult
    estimate::Float64
    se::Float64
    se_iid::Float64
    ci_low::Float64
    ci_high::Float64
    p_value::Float64
    n::Int
    folds::Int
    fold_strategy::Symbol
    kernel::Symbol
    lambda_treatment::Float64
    lambda_outcome::Float64
    hac_bandwidth::Float64
    hac_kernel::Symbol
    psd_floored::Bool
    ic::Vector{Float64}
    diagnostics::SpatialConfoundingDiagnostics
end

function Base.show(io::IO, r::SpatialPlusResult)
    print(
        io,
        "SpatialPlusResult(estimate=", round(r.estimate; digits = 4),
        ", se_hac=", round(r.se; digits = 4),
        ", se_iid=", round(r.se_iid; digits = 4),
        ", 95% CI=[", round(r.ci_low; digits = 4), ", ", round(r.ci_high; digits = 4), "]",
        ", overlap=:", r.diagnostics.spatial_overlap_status,
        ", R²_space=", round(r.diagnostics.r2_exposure_space; digits = 3),
        ")",
    )
end

"""Fit penalised ridge regression with unpenalised leading columns (e.g. intercept + linear trend + covariates)."""
function _fit_penalised_smooth(
    X::Matrix{Float64},
    y::Vector{Float64},
    n_unpenalised::Int;
    lambda::Union{Nothing, Real} = nothing,
    lambda_grid = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
)
    n, p = size(X)
    XtX = X' * X
    Xty = X' * y
    if lambda !== nothing
        λ = Float64(lambda)
        λ >= 0 || throw(ArgumentError("lambda must be non-negative; got $λ"))
        A = copy(XtX)
        @inbounds for j in (n_unpenalised + 1):p
            A[j, j] += λ
        end
        @inbounds for j in 1:n_unpenalised
            A[j, j] += 1e-10
        end
        β = A \ Xty
        return β, λ
    end
    # Select λ by generalised cross-validation (GCV)
    best_gcv = Inf
    best_β = zeros(Float64, p)
    best_λ = first(lambda_grid)
    A = similar(XtX)
    for λ in lambda_grid
        copyto!(A, XtX)
        @inbounds for j in (n_unpenalised + 1):p
            A[j, j] += λ
        end
        @inbounds for j in 1:n_unpenalised
            A[j, j] += 1e-10
        end
        F = cholesky(Symmetric(A); check = false)
        if !issuccess(F)
            continue
        end
        β = F \ Xty
        resid = y .- X * β
        rss = sum(abs2, resid)
        # Effective degrees of freedom tr(H) = tr(A^{-1} X'X)
        Ainv_XtX = F \ XtX
        edf = clamp(tr(Ainv_XtX), 1.0, n - 1.0)
        denom = (1.0 - edf / n)^2
        gcv = (rss / n) / max(denom, 1e-8)
        if gcv < best_gcv
            best_gcv = gcv
            best_β = β
            best_λ = λ
        end
    end
    return best_β, best_λ
end

"""
    spatial_confounding_diagnostics(df, treatment, outcome, coords; n_knots=nothing, kernel=:tps, bandwidth=nothing, metric=:euclidean) -> SpatialConfoundingDiagnostics

Evaluate spatial autocorrelation and scale separation for `(treatment, outcome)`
at `coords`. Pass `metric = :haversine` for 2-column `(lon, lat)` decimal
degrees (bandwidth in km). Reports Moran's ``I`` for raw exposure, raw outcome,
and spatially residualised exposure alongside ``R^2_{A \\sim s}`` and
`spatial_overlap_status` (`:good`, `:weak`, or `:collinear`).
"""
function spatial_confounding_diagnostics(
    df::AbstractDataFrame,
    treatment::Symbol,
    outcome::Symbol,
    coords;
    n_knots::Union{Nothing, Int} = nothing,
    kernel::Symbol = :tps,
    bandwidth::Union{Nothing, Real} = nothing,
    metric::Symbol = :euclidean,
)
    _validate_requested_columns(df, [treatment, outcome])
    S = _extract_coords(df, coords)
    a = Float64.(df[!, treatment])
    y = Float64.(df[!, outcome])
    d = size(S, 2)
    _validate_spatial_metric(metric, d)
    B, spec = spatial_basis(S; n_knots = n_knots, kernel = kernel, metric = metric)
    β_a, _ = _fit_penalised_smooth(B, a, 1 + d)
    a_hat = B * β_a
    a_resid = a .- a_hat
    ss_tot = sum(abs2, a .- mean(a))
    ss_res = sum(abs2, a_resid)
    r2 = ss_tot > 1e-15 ? clamp(1.0 - ss_res / ss_tot, 0.0, 1.0) : 1.0
    status = if r2 >= 0.98
        :collinear
    elseif r2 >= 0.85
        :weak
    else
        :good
    end
    bw = bandwidth === nothing ? _default_spatial_bandwidth(S; metric = metric) : Float64(bandwidth)
    mi_a = morans_i(a, S; bandwidth = bw, metric = metric).I
    mi_y = morans_i(y, S; bandwidth = bw, metric = metric).I
    mi_r = morans_i(a_resid, S; bandwidth = bw, metric = metric).I
    return SpatialConfoundingDiagnostics(mi_a, mi_y, mi_r, r2, status, size(spec.knots, 1), bw)
end

"""
    run_spatial_plus(df, treatment, outcome, coords; baseline=Symbol[], folds=5, fold_strategy=:random, n_knots=nothing, kernel=:tps, metric=:euclidean, lambda=nothing, hac_bandwidth=nothing, hac_kernel=:bartlett, alpha=0.05, rng=StableRNG(42)) -> SpatialPlusResult

Estimate the causal effect of `treatment` on `outcome` under smooth unmeasured
spatial confounding via cross-fitted **Spatial+ / Robinson double-ML**
(Dupont, Wood & Augustin, 2022, *Biometrics*; Gilbert et al., 2025, *JASA*;
Chernozhukov et al., 2018):

1. Splits observations into `folds` infill random folds (`fold_strategy = :random`,
   default — required so the spatial smooth interpolates rather than extrapolates
   across held-out regions) or contiguous spatial blocks (`fold_strategy = :spatial_block`
   via [`spatial_block_folds`](@ref), useful for out-of-region predictive checks).
2. Within each training fold, fits a penalised thin-plate spline (or Gaussian
   RBF) spatial smooth plus any measured `baseline` covariates to both
   `treatment` and `outcome` (penalty ``\\lambda`` chosen by GCV unless supplied),
   and evaluates out-of-fold residuals ``\\tilde{A}_i, \\tilde{Y}_i`` without
   spatial basis leakage.
3. Computes the orthogonal score estimator
   ``\\hat{\\beta} = \\frac{\\sum_i \\tilde{A}_i \\tilde{Y}_i}{\\sum_i \\tilde{A}_i^2}``
   and influence function
   ``\\psi_i = \\frac{\\tilde{A}_i (\\tilde{Y}_i - \\hat{\\beta} \\tilde{A}_i)}{\\frac{1}{n}\\sum_j \\tilde{A}_j^2}``.
4. Computes Conley spatial HAC variance ([`spatial_hac_variance`](@ref)) on `ic`
   alongside i.i.d. EIF variance and [`spatial_confounding_diagnostics`](@ref).

# Identification assumption
Identification requires that any unmeasured spatial confounder ``U(s)`` is
smoothly captured by the spatial basis ``\\Phi(s)`` while `treatment` retains
independent fine-scale / non-spatial variation (``R^2_{A \\sim s} < 1``).
Inspect `result.diagnostics.spatial_overlap_status` before interpreting
estimates.
"""
function run_spatial_plus(
    df::AbstractDataFrame,
    treatment::Symbol,
    outcome::Symbol,
    coords;
    baseline::AbstractVector{Symbol} = Symbol[],
    folds::Int = 5,
    fold_strategy::Symbol = :random,
    n_knots::Union{Nothing, Int} = nothing,
    kernel::Symbol = :tps,
    metric::Symbol = :euclidean,
    lambda::Union{Nothing, Real} = nothing,
    hac_bandwidth::Union{Nothing, Real} = nothing,
    hac_kernel::Symbol = :bartlett,
    alpha::Real = 0.05,
    rng::AbstractRNG = StableRNG(42),
)
    fold_strategy in (:spatial_block, :random) ||
        throw(ArgumentError("fold_strategy must be :spatial_block or :random; got :$fold_strategy"))
    (0.0 < alpha < 1.0) || throw(ArgumentError("alpha must lie in (0, 1); got $alpha"))
    _validate_requested_columns(df, vcat([treatment, outcome], collect(Symbol, baseline)))
    S = _extract_coords(df, coords)
    n, d = size(S)
    _validate_spatial_metric(metric, d)
    n >= 10 || throw(ArgumentError("run_spatial_plus requires at least 10 observations; got $n"))
    K = min(folds, max(2, div(n, 3)))
    a = Float64.(df[!, treatment])
    y = Float64.(df[!, outcome])
    all(isfinite, a) || throw(ArgumentError("treatment column :$treatment contains non-finite values"))
    all(isfinite, y) || throw(ArgumentError("outcome column :$outcome contains non-finite values"))

    fold_sets = if fold_strategy === :spatial_block
        spatial_block_folds(S, K; metric = metric)
    else
        perm = randperm(rng, n)
        [perm[i:K:n] for i in 1:K]
    end

    a_resid = Vector{Float64}(undef, n)
    y_resid = Vector{Float64}(undef, n)
    λ_a_vals = Float64[]
    λ_y_vals = Float64[]

    has_w = !isempty(baseline)
    W_all = has_w ? transform_covariates(fit_covariate_schema(df, baseline), df) : zeros(Float64, n, 0)
    p_w = size(W_all, 2)

    for test_idx in fold_sets
        train_idx = _complement_indices(n, test_idx)
        S_tr = S[train_idx, :]
        S_te = S[test_idx, :]
        B_tr, spec = spatial_basis(S_tr; n_knots = n_knots, kernel = kernel, metric = metric)
        B_te = transform_spatial_basis(spec, S_te)
        # Put unpenalised columns first: intercept + d linear coords + p_w baseline covariates, then radial knots
        X_tr = has_w ? hcat(B_tr[:, 1:(1 + d)], W_all[train_idx, :], B_tr[:, (2 + d):end]) : B_tr
        X_te = has_w ? hcat(B_te[:, 1:(1 + d)], W_all[test_idx, :], B_te[:, (2 + d):end]) : B_te
        n_unpen = 1 + d + p_w

        β_a, λ_a = _fit_penalised_smooth(X_tr, a[train_idx], n_unpen; lambda = lambda)
        β_y, λ_y = _fit_penalised_smooth(X_tr, y[train_idx], n_unpen; lambda = lambda)
        push!(λ_a_vals, λ_a)
        push!(λ_y_vals, λ_y)

        a_resid[test_idx] .= a[test_idx] .- X_te * β_a
        y_resid[test_idx] .= y[test_idx] .- X_te * β_y
    end

    denom = sum(abs2, a_resid)
    denom > 1e-12 || throw(ArgumentError(
        "spatially residualised treatment has near-zero variance (denom=$denom); " *
        "treatment may be collinear with spatial coordinates",
    ))
    β_hat = dot(a_resid, y_resid) / denom
    scale_denom = denom / n
    ic = [a_resid[i] * (y_resid[i] - β_hat * a_resid[i]) / scale_denom for i in 1:n]

    hac = spatial_hac_variance(ic, S; bandwidth = hac_bandwidth, kernel = hac_kernel, metric = metric)
    z_crit = quantile(Normal(), 1.0 - Float64(alpha) / 2.0)
    ci_low = β_hat - z_crit * hac.se
    ci_high = β_hat + z_crit * hac.se
    pval = hac.se > 0.0 ? 2.0 * ccdf(Normal(), abs(β_hat / hac.se)) : (β_hat == 0.0 ? 1.0 : 0.0)
    diag = spatial_confounding_diagnostics(
        df, treatment, outcome, coords;
        n_knots = n_knots, kernel = kernel, bandwidth = hac.bandwidth, metric = metric,
    )
    return SpatialPlusResult(
        β_hat, hac.se, hac.se_iid, ci_low, ci_high, pval, n, K, fold_strategy, kernel,
        median(λ_a_vals), median(λ_y_vals), hac.bandwidth, hac.kernel, hac.psd_floored,
        ic, diag,
    )
end

"""
    simulate_spatial_confounding(n; β=1.5, σ_a=0.6, σ_y=0.5, confounder_strength=2.0, spatial_exposure_strength=1.5, rng=StableRNG(42)) -> (DataFrame, NamedTuple)

Generate a synthetic 2D spatial-confounding dataset on ``[0, 1]^2`` where an
unmeasured smooth spatial surface ``U(s) = \\sin(\\pi s_1) \\cos(\\pi s_2) + 0.5 s_1``
confounds both exposure ``A`` and outcome ``Y``, while ``A`` retains independent
fine-scale variation ``\\varepsilon_A \\sim \\mathcal{N}(0, \\sigma_a^2)``.

Returns `(df, truth)` with columns `s1`, `s2`, `W`, `A`, `Y` (and unobserved `U`
excluded from `df`, returned in `truth`).
"""
function simulate_spatial_confounding(
    n::Int;
    β::Real = 1.5,
    σ_a::Real = 0.6,
    σ_y::Real = 0.5,
    confounder_strength::Real = 2.0,
    spatial_exposure_strength::Real = 1.5,
    rng::AbstractRNG = StableRNG(42),
)
    s1 = rand(rng, n)
    s2 = rand(rng, n)
    W = randn(rng, n)
    U = [sin(π * s1[i]) * cos(π * s2[i]) + 0.5 * s1[i] for i in 1:n]
    A = Float64(spatial_exposure_strength) .* U .+ 0.4 .* W .+ Float64(σ_a) .* randn(rng, n)
    Y = Float64(β) .* A .+ Float64(confounder_strength) .* U .+ 0.5 .* W .+ Float64(σ_y) .* randn(rng, n)
    df = DataFrame(s1 = s1, s2 = s2, W = W, A = A, Y = Y)
    return df, (β = Float64(β), U = U)
end
