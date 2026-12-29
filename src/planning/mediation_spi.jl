"""
    CausalTargeted.MediationSPI

Internal service-provider interface (SPI) exposing low-level `CausalTargeted`
helpers required by the companion package `CausalMediation.jl`.

This submodule is intentionally **not** exported from `CausalTargeted` so the
public export surface stays lean. Companion packages should call
`CausalTargeted.MediationSPI.<fn>` (or import selectively from
`CausalTargeted.MediationSPI`) rather than reaching into private
`CausalTargeted._*` functions.

# Stability

Symbols exported by `MediationSPI` are semver-tracked across `CausalTargeted`
minor releases for `CausalMediation.jl`. Existing private `CausalTargeted._*`
implementations remain in place during transition, but new cross-package calls
should target `MediationSPI`.
"""
module MediationSPI

import ..CausalTargeted

# ---------------------------------------------------------------------------
# Design matrices, treatment factorisation & counterfactual frames
# ---------------------------------------------------------------------------

"""
    counterfactual_frame(df, trt, a_cf) -> DataFrame

Return a copy of `df` with treatment column `trt` replaced by `a_cf`.
"""
counterfactual_frame(args...; kwargs...) =
    CausalTargeted._counterfactual_frame(args...; kwargs...)

"""
    covariate_matrix(schema, df) -> Matrix{Float64}
    covariate_matrix(df, covariates) -> Matrix{Float64}

Build a numeric covariate design matrix from `df` using a fitted
`CovariateSchema` or explicit covariate column list.
"""
covariate_matrix(args...; kwargs...) =
    CausalTargeted._covariate_matrix(args...; kwargs...)

"""
    factorise_treatment(a) -> Vector

Normalise a discrete treatment vector into a canonical categorical/level
representation.
"""
factorise_treatment(args...; kwargs...) =
    CausalTargeted._factorise_treatment(args...; kwargs...)

# ---------------------------------------------------------------------------
# Density ratios & clever covariates (continuous & discrete)
# ---------------------------------------------------------------------------

"""
    gaussian_density(x, μ, σ) -> Float64

Evaluate the univariate Gaussian density at `x` with mean `μ` and standard
deviation `σ`.
"""
gaussian_density(args...; kwargs...) =
    CausalTargeted._gaussian_density(args...; kwargs...)

"""
    mtp_clever_covariate_gaussian(a_obs, a_shift, μ, σ) -> Vector{Float64}

Compute Gaussian density-ratio clever covariates for a continuous modified
treatment policy shift.
"""
mtp_clever_covariate_gaussian(args...; kwargs...) =
    CausalTargeted._mtp_clever_covariate_gaussian(args...; kwargs...)

"""
    mtp_clever_covariate_clamp_aware(a_obs, μ, σ, shift, L, U) -> Vector{Float64}

Compute clamp-aware Gaussian density-ratio clever covariates on bounds `[L, U]`.
"""
mtp_clever_covariate_clamp_aware(args...; kwargs...) =
    CausalTargeted._mtp_clever_covariate_clamp_aware(args...; kwargs...)

"""
    fit_discrete_density_ratio(args...; kwargs...)

Fit a classification-based discrete density-ratio estimator on training folds.
"""
fit_discrete_density_ratio(args...; kwargs...) =
    CausalTargeted._fit_discrete_density_ratio(args...; kwargs...)

"""
    ratio_from_discrete_classifier(args...; kwargs...) -> Vector{Float64}

Evaluate discrete density ratios from a fitted classifier on evaluation rows.
"""
ratio_from_discrete_classifier(args...; kwargs...) =
    CausalTargeted._ratio_from_discrete_classifier(args...; kwargs...)

# ---------------------------------------------------------------------------
# Parallel grid & deterministic RNG helpers
# ---------------------------------------------------------------------------

"""
    parallel_delta_jobs(deltas, strata) -> Vector

Enumerate `(stratum, delta)` job descriptors for threaded grid execution.
"""
parallel_delta_jobs(args...; kwargs...) =
    CausalTargeted._parallel_delta_jobs(args...; kwargs...)

"""
    rng_base_seed(rng) -> UInt

Derive a deterministic base seed from `rng` for per-job RNG streams.
"""
rng_base_seed(args...; kwargs...) =
    CausalTargeted._rng_base_seed(args...; kwargs...)

"""
    job_rng(base_seed, job_index, stratum, delta) -> StableRNG

Construct a reproducible per-job `StableRNG` salted by job index, stratum, and
shift value.
"""
job_rng(args...; kwargs...) =
    CausalTargeted._job_rng(args...; kwargs...)

# ---------------------------------------------------------------------------
# Hierarchical Bayesian Gaussian VI & PSIS diagnostics
# ---------------------------------------------------------------------------

"""
    FrozenAffineDesignTransform

Affine column standardisation transform shared between `CausalTargeted` and
`CausalMediation` hierarchical Bayesian Gaussian fits.
"""
const FrozenAffineDesignTransform = CausalTargeted.FrozenAffineDesignTransform

"""
    detect_intercept_column(X) -> Union{Int, Nothing}

Return the index of a constant unit intercept column in `X`, or `nothing`.
"""
detect_intercept_column(args...; kwargs...) =
    CausalTargeted._detect_intercept_column(args...; kwargs...)

"""
    freeze_affine_transform(X; kwargs...) -> FrozenAffineDesignTransform

Compute and freeze column standardisation parameters for design matrix `X`.
"""
freeze_affine_transform(args...; kwargs...) =
    CausalTargeted._freeze_affine_transform(args...; kwargs...)

"""
    apply_affine_transform(X, transform) -> Matrix{Float64}

Apply a `FrozenAffineDesignTransform` to design matrix `X`.
"""
apply_affine_transform(args...; kwargs...) =
    CausalTargeted._apply_affine_transform(args...; kwargs...)

"""
    transform_prior(prior, transform)

Map a coefficient prior into the standardised design coordinates of `transform`.
"""
transform_prior(args...; kwargs...) =
    CausalTargeted._transform_prior(args...; kwargs...)

"""
    cluster_sufficient_stats(X, y, cluster_ids)

Accumulate cluster-level sufficient statistics for hierarchical Gaussian VI.
"""
cluster_sufficient_stats(args...; kwargs...) =
    CausalTargeted._cluster_sufficient_stats(args...; kwargs...)

"""
    structured_vi_hierarchical_gaussian(stats, prior; kwargs...)

Run structured variational inference for a one-level hierarchical Gaussian
model from cluster sufficient statistics.
"""
structured_vi_hierarchical_gaussian(args...; kwargs...) =
    CausalTargeted._structured_vi_hierarchical_gaussian(args...; kwargs...)

"""
    untransform_block_state(state, transform)

Map a fitted hierarchical Gaussian VI block state back to original coordinates.
"""
untransform_block_state(args...; kwargs...) =
    CausalTargeted._untransform_block_state(args...; kwargs...)

"""
    cluster_log_importance_ratios(stats, args...; kwargs...) -> Vector{Float64}

Evaluate log importance ratios for PSIS diagnostics of a hierarchical Gaussian
VI fit.
"""
cluster_log_importance_ratios(args...; kwargs...) =
    CausalTargeted._cluster_log_importance_ratios(args...; kwargs...)

"""
    psis_weighted_summary(draws, log_ratios; level = 0.95)

Compute PSIS-weighted posterior summary and Pareto-``\\hat{k}`` diagnostics.
"""
psis_weighted_summary(args...; kwargs...) =
    CausalTargeted._psis_weighted_summary(args...; kwargs...)

"""
    psis_backend(backend::Symbol = :builtin)

Resolve the PSIS smoother backend (`:builtin` or `:psisjl`).
"""
psis_backend(backend::Symbol = :builtin) = CausalTargeted._psis_backend(backend)

# ---------------------------------------------------------------------------
# Internal mediation synthetic DGPs
# ---------------------------------------------------------------------------

"""
    simulate_mediation(n; kwargs...)

Generate synthetic binary-treatment linear mediation data for tests and
validation.
"""
simulate_mediation(args...; kwargs...) =
    CausalTargeted.simulate_mediation(args...; kwargs...)

"""
    simulate_continuous_mtp_mediation(n; kwargs...)

Generate synthetic continuous-exposure mediation data for MTP ``\\delta``-grids.
"""
simulate_continuous_mtp_mediation(args...; kwargs...) =
    CausalTargeted.simulate_continuous_mtp_mediation(args...; kwargs...)

"""
    simulate_intermediate_confounding_mediation(n; kwargs...)

Generate synthetic mediation data with an intermediate treatment-induced
confounder (`moc`).
"""
simulate_intermediate_confounding_mediation(args...; kwargs...) =
    CausalTargeted.simulate_intermediate_confounding_mediation(args...; kwargs...)

"""
    complement_indices(n::Int, excluded::AbstractVector{Int}) -> Vector{Int}

Return the sorted complement of `excluded` in `1:n` without hash-set overhead.
"""
complement_indices(n::Int, excluded::AbstractVector{Int}) =
    CausalTargeted._complement_indices(n, excluded)

export counterfactual_frame, covariate_matrix, factorise_treatment, complement_indices
export gaussian_density, mtp_clever_covariate_gaussian, mtp_clever_covariate_clamp_aware
export fit_discrete_density_ratio, ratio_from_discrete_classifier
export parallel_delta_jobs, rng_base_seed, job_rng
export FrozenAffineDesignTransform, detect_intercept_column, freeze_affine_transform
export apply_affine_transform, transform_prior, cluster_sufficient_stats
export structured_vi_hierarchical_gaussian, untransform_block_state
export cluster_log_importance_ratios, psis_weighted_summary, psis_backend
export simulate_mediation, simulate_continuous_mtp_mediation
export simulate_intermediate_confounding_mediation

end
