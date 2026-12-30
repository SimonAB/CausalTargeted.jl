# Two-part hierarchical Bayesian hurdle model (Bernoulli-logit presence +
# zero-truncated Poisson / NB2 or log-normal positive intensity).

"""
    ClusterHurdlePrior(; presence::ClusterLogisticPrior,
        intensity::Union{ClusterCountPrior, ClusterGaussianPrior})

Explicit two-part hierarchical hurdle prior combining a presence-part
`ClusterLogisticPrior` and a positive-intensity `ClusterCountPrior` (for
`family = :poisson` or `:nb2`) or `ClusterGaussianPrior` (for `family = :lognormal`).
"""
struct ClusterHurdlePrior
    presence::ClusterLogisticPrior
    intensity::Union{ClusterCountPrior, ClusterGaussianPrior}
end

ClusterHurdlePrior(; presence::ClusterLogisticPrior,
        intensity::Union{ClusterCountPrior, ClusterGaussianPrior}) =
    ClusterHurdlePrior(presence, intensity)

"""
Typed two-part hierarchical hurdle fit combining a Bernoulli-logit presence fit
(`BayesianClusterLogisticFit`) and a positive-intensity fit
(`BayesianClusterCountFit` for `:poisson`/`:nb2`, or `BayesianClusterGCompFit`
on `log(y) - offset` for `:lognormal`).
"""
struct BayesianClusterHurdleFit
    presence_fit::BayesianClusterLogisticFit
    intensity_fit::Union{BayesianClusterCountFit, BayesianClusterGCompFit}
    family::Symbol
    status::Symbol
    converged::Bool
    prior::ClusterHurdlePrior
    outcome::Symbol
    treatment::Symbol
    covariates::Vector{Symbol}
    cluster::Symbol
    offset::Union{Nothing, Symbol}
    metadata::NamedTuple
end

"""
    fit_bayesian_cluster_hurdle(data, outcome, treatment, covariates; cluster,
        prior::ClusterHurdlePrior, family=:nb2, basis=nothing,
        identification=nothing, handle_missing=:error, maxiter=1000,
        tol=1e-8, standardize=true, offset=nothing)

Fit a two-part hierarchical Bayesian hurdle model for zero-inflated outcomes:
Part 1 fits binary presence `I(Y > 0)` via `fit_bayesian_cluster_logistic`, and
Part 2 fits positive intensity `Y | Y > 0` via:
- `fit_bayesian_cluster_count` with `zero_truncated = true` (`family = :poisson` or `:nb2`, requiring `ClusterCountPrior` and non-negative integer counts), or
- `fit_bayesian_cluster_gcomp` on `log(Y) - offset` (`family = :lognormal`, requiring `ClusterGaussianPrior` and non-negative finite real outcomes).

When `offset` is provided (a column `Symbol` or finite numeric vector of log
exposure / effort), it shifts the linear predictor `η = X * β + b[cluster] + offset`
of the positive-intensity model while keeping binary presence un-offset.
"""
function fit_bayesian_cluster_hurdle(data::AbstractDataFrame, outcome::Symbol,
        treatment::Symbol, covariates::AbstractVector{Symbol};
        cluster::Symbol, prior::ClusterHurdlePrior, family::Symbol = :nb2,
        basis = nothing, identification = nothing, handle_missing::Symbol = :error,
        maxiter::Integer = 1000, tol::Real = 1e-8, standardize::Bool = true,
        offset::Union{Nothing, Symbol, AbstractVector{<:Real}} = nothing)
    family in (:poisson, :nb2, :lognormal) ||
        throw(ArgumentError("family must be :poisson, :nb2, or :lognormal"))
    if family === :lognormal
        prior.intensity isa ClusterGaussianPrior || throw(ArgumentError(
            "family = :lognormal requires prior.intensity to be a ClusterGaussianPrior"))
    else
        prior.intensity isa ClusterCountPrior || throw(ArgumentError(
            "family = :$family requires prior.intensity to be a ClusterCountPrior"))
    end
    _validate_requested_columns(data, [outcome, cluster])
    observed = findall(!ismissing, data[!, outcome])
    length(observed) == nrow(data) || handle_missing == :mar || throw(ArgumentError(
        "missing outcomes require explicit handle_missing=:mar"))
    covs = collect(covariates)
    off = _resolve_fit_offset(data, observed, offset, outcome, treatment, covs, cluster)

    # Build binary presence column cleanly without mutating caller DataFrame
    df_pres = copy(data)
    pres_col = Vector{Union{Missing, Int}}(undef, nrow(data))
    @inbounds for i in 1:nrow(data)
        v = data[i, outcome]
        if ismissing(v)
            pres_col[i] = missing
        elseif family === :lognormal
            (v isa Real && isfinite(v) && v >= 0) ||
                throw(ArgumentError("lognormal hurdle outcome must be non-negative finite real values"))
            pres_col[i] = v > 0 ? 1 : 0
        else
            (v isa Real && isfinite(v) && isinteger(v) && v >= 0) ||
                throw(ArgumentError("hurdle outcome must be non-negative integer counts"))
            pres_col[i] = v > 0 ? 1 : 0
        end
    end
    df_pres[!, outcome] = pres_col

    pos_in_obs = findall(i -> data[i, outcome] > 0, observed)
    !isempty(pos_in_obs) || throw(ArgumentError("hurdle fitting requires at least one positive outcome"))
    pos_rows = observed[pos_in_obs]
    df_pos = data[pos_rows, :]
    if basis === nothing
        for col in [treatment; covs]
            full_col = _encode_bayesian_column(data[observed, col])
            if !(Base.nonmissingtype(eltype(full_col)) <: Real)
                full_levels = collect(StatsModels.levels(full_col))
                pos_enc = _encode_bayesian_column(df_pos[!, col])
                if Set(StatsModels.levels(pos_enc)) != Set(full_levels)
                    df_pos[!, col] = categorical(pos_enc; levels = full_levels)
                end
            end
        end
    end

    pres_fit = fit_bayesian_cluster_logistic(df_pres, outcome, treatment, covariates;
        cluster, prior = prior.presence, basis, identification, handle_missing,
        maxiter, tol, standardize)
    int_fit = if family === :lognormal
        df_pos[!, outcome] = Float64[
            log(Float64(data[pos_rows[k], outcome])) - off.values[pos_in_obs[k]]
            for k in eachindex(pos_rows)]
        fit_bayesian_cluster_gcomp(df_pos, outcome, treatment, covariates;
            cluster, prior = prior.intensity, basis, identification,
            handle_missing = :error, maxiter, tol, standardize)
    else
        int_offset = offset === nothing ? nothing :
            (offset isa Symbol ? offset : off.values[pos_in_obs])
        fit_bayesian_cluster_count(df_pos, outcome, treatment, covariates;
            cluster, prior = prior.intensity, family, zero_truncated = true,
            basis, identification, handle_missing = :error, maxiter, tol, standardize,
            offset = int_offset)
    end

    converged = pres_fit.converged && int_fit.converged
    status = converged ? :converged : :maxiter_reached
    metadata = (; identification_status = pres_fit.metadata.identification_status,
        outcome_model_status = :user_assumed,
        likelihood = Symbol("hierarchical_hurdle_$(family)"),
        family, n_observed = length(observed), n_positive = length(pos_rows),
        zero_fraction = 1.0 - length(pos_rows) / length(observed),
        part_statuses = (; presence = pres_fit.status, intensity = int_fit.status),
        independent_part_random_effects = true,
        has_offset = offset !== nothing,
        offset_source = off.source,
        offset_column = off.column)
    return BayesianClusterHurdleFit(pres_fit, int_fit, family, status, converged,
        prior, outcome, treatment, covs, cluster, off.column, metadata)
end

@inline _marginal_lognormal_mean(η::Float64, σ2_tot::Float64) =
    exp(clamp(η + 0.5 * σ2_tot, -50.0, 50.0))

function _sample_lognormal_global_draws(fit::BayesianClusterGCompFit, S::Int,
        rng::AbstractRNG, use_student_t::Bool)
    if use_student_t
        prop = _draw_student_t_logistic_proposal(
            fit.block_state, fit.cluster_shape, fit.cluster_scale, S, rng)
        μ_leps = log(fit.residual_scale) - SpecialFunctions.digamma(fit.residual_shape)
        sd_leps = 1.25 * sqrt(SpecialFunctions.trigamma(fit.residual_shape))
        t_eps = LocationScale(μ_leps, sd_leps, TDist(7.0))
        log_σ2_eps_draws = [rand(rng, t_eps) for _ in 1:S]
        σ2_eps_draws = exp.(log_σ2_eps_draws)
        log_q = prop.log_q .+ [logpdf(t_eps, log_σ2_eps_draws[s]) for s in 1:S]
        return (; beta_draws = prop.beta_draws, σ2_eps_draws,
            σ2_b_draws = prop.σ2_b_draws,
            log_σ2_eps_draws, log_σ2_b_draws = prop.log_σ2_b_draws, log_q)
    end
    p = length(fit.posterior_mean)
    Zβ = randn(rng, p, S)
    ldiv!(fit.block_state.beta_precision_chol.U, Zβ)
    beta_draws = Zβ .+ fit.posterior_mean
    σ2_eps_draws = [rand(rng, InverseGamma(fit.residual_shape, fit.residual_scale)) for _ in 1:S]
    σ2_b_draws = [rand(rng, InverseGamma(fit.cluster_shape, fit.cluster_scale)) for _ in 1:S]
    return (; beta_draws, σ2_eps_draws, σ2_b_draws,
        log_σ2_eps_draws = log.(σ2_eps_draws),
        log_σ2_b_draws = log.(σ2_b_draws),
        log_q = Float64[])
end

@inline function _hurdle_intensity_params(d2, s::Int, marginalize::Bool, ::Val{:lognormal})
    σ2_tot = d2.σ2_eps_draws[s] + (marginalize ? d2.σ2_b_draws[s] : 0.0)
    return (σ2_tot, 1.0)
end

@inline function _hurdle_intensity_params(d2, s::Int, marginalize::Bool, ::Val{F}) where {F}
    σ2 = marginalize ? sqrt(d2.σ2_b_draws[s]) : 0.0
    θs = F === :nb2 ? exp(d2.log_disp_draws[s]) : 1.0
    return (σ2, θs)
end

@inline _hurdle_intensity_mean(η2::Float64, p1::Float64, p2::Float64, ::Val{:lognormal}) =
    _marginal_lognormal_mean(η2, p1)

@inline _hurdle_intensity_mean(η2::Float64, p1::Float64, p2::Float64, ::Val{F}) where {F} =
    _marginal_count_mean(η2, p1, F, p2, true)

function _accumulate_hurdle_draws!(all_draws::Matrix{Float64},
        η1_obs::Matrix{Float64}, η2_obs::Matrix{Float64},
        η1_pols::Vector{Matrix{Float64}}, η2_pols::Vector{Matrix{Float64}},
        w::Vector{Float64}, d1, d2, marginalize_random_effects::Bool, fam::Val)
    n_target, S = size(η1_obs)
    m = length(η1_pols)
    @inbounds for s in 1:S
        σ1 = marginalize_random_effects ? sqrt(d1.σ2_b_draws[s]) : 0.0
        p1_int, p2_int = _hurdle_intensity_params(d2, s, marginalize_random_effects, fam)
        obs_p = 0.0; obs_int = 0.0; obs_ov = 0.0
        for i in 1:n_target
            pi_ = _marginal_logistic_prob(η1_obs[i, s], σ1)
            mi_ = _hurdle_intensity_mean(η2_obs[i, s], p1_int, p2_int, fam)
            wi = w[i]
            obs_p += wi * pi_
            obs_int += wi * mi_
            obs_ov += wi * (pi_ * mi_)
        end
        for j in 1:m
            p_mat = η1_pols[j]; i_mat = η2_pols[j]
            pol_p = 0.0; pol_int = 0.0; pol_ov = 0.0
            for i in 1:n_target
                pi_ = _marginal_logistic_prob(p_mat[i, s], σ1)
                mi_ = _hurdle_intensity_mean(i_mat[i, s], p1_int, p2_int, fam)
                wi = w[i]
                pol_p += wi * pi_
                pol_int += wi * mi_
                pol_ov += wi * (pi_ * mi_)
            end
            all_draws[j, s] = pol_ov - obs_ov
            all_draws[m + j, s] = pol_p - obs_p
            all_draws[2 * m + j, s] = pol_int - obs_int
        end
    end
    return all_draws
end

function _slice_hurdle_part(μ, sd, lo, hi, mc, cov_full, rng_idx)
    return (; mean = μ[rng_idx], sd = sd[rng_idx], lower = lo[rng_idx],
        upper = hi[rng_idx], mcse = mc[rng_idx],
        covariance = Matrix(Symmetric(cov_full[rng_idx, rng_idx])))
end

"""
    bayesian_policy_contrast(fit::BayesianClusterHurdleFit, target, policy;
        deltas, n_draws=2000, rng=Random.default_rng(), level=0.95,
        mc_level=0.95, weighting=:individual, cluster=fit.cluster,
        correction=:none, psis_backend=:builtin, marginalize_random_effects=true, offset=nothing)

Joint marginal `:policy_vs_observed` contrasts from a fitted two-part
hierarchical hurdle model, returning `overall` (combined expected outcome
contrast), `presence` (binary prevalence contrast), and `intensity`
(positive-part intensity contrast) evaluated on shared posterior draws.

For `family = :lognormal`, positive-part expectations use the exact log-normal
back-transformation `exp(η₂ + 0.5 * σ²)` with `σ² = σ_ε² + σ_{b,2}²` (or `σ_ε²`
when `marginalize_random_effects = false`).

When `offset` is provided (or inferred from `target[!, fit.offset]` when
`offset === nothing`), it shifts the positive-intensity linear predictor while
keeping binary presence un-offset.
"""
function bayesian_policy_contrast(fit::BayesianClusterHurdleFit, target::AbstractDataFrame, policy;
        deltas, n_draws::Integer = 2000, rng::AbstractRNG = Random.default_rng(),
        level::Real = 0.95, mc_level::Real = 0.95, weighting::Symbol = :individual,
        cluster::Union{Nothing, Symbol} = fit.cluster, correction::Symbol = :none, psis_backend::Symbol = :builtin,
        marginalize_random_effects::Bool = true,
        offset::Union{Nothing, Real, Symbol, AbstractVector{<:Real}} = nothing)
    pf, inf = fit.presence_fit, fit.intensity_fit
    inp = _prepare_bayesian_contrast_inputs(pf, target, policy;
        deltas, n_draws, level, mc_level, weighting, cluster, correction, check_mc_level = false)
    int_designs = _build_bayesian_policy_designs(inf, inp.frame, inp.a, inp.discrete_values,
        inp.deltas, policy; target)
    off_res = _resolve_contrast_offset(fit.offset, target, offset)
    fit_meta = (; fit.metadata..., contrast_offset_mode = off_res.mode,
        contrast_offset_column = off_res.column)
    m, n_target, w = inp.m, inp.n_target, inp.w
    p1 = inp.p
    X1_obs, X1_pols = inp.X_obs, inp.X_policies
    X2_obs, X2_pols = int_designs.X_obs, int_designs.X_policies

    target_kind = marginalize_random_effects ? :fixed_cohort_marginal : :fixed_cohort_conditional_b0
    if fit.status !== :converged
        nan_vec = fill(NaN, m)
        nan_mat = fill(NaN, m, m)
        metadata = (; fit_meta..., functional = :policy_vs_observed,
            factual_reference = :observed, target = target_kind, weighting, n_target,
            level = Float64(level), n_draws = Int(n_draws), correction,
            uncertainty = :unavailable, intervals = :unavailable, intervals_available = false)
        part_na = (; mean = nan_vec, sd = nan_vec, lower = nan_vec, upper = nan_vec,
            mcse = nan_vec, covariance = nan_mat)
        return (; deltas = inp.deltas, mean = nan_vec, sd = nan_vec, lower = nan_vec, upper = nan_vec,
            mcse = nan_vec, covariance = nan_mat,
            overall = part_na, presence = part_na, intensity = part_na, metadata)
    end

    S = Int(n_draws)
    use_t = correction === :psis
    if use_t
        d1 = _draw_student_t_logistic_proposal(pf.block_state, pf.cluster_shape, pf.cluster_scale, S, rng)
    else
        Z1 = randn(rng, p1, S)
        ldiv!(pf.block_state.beta_precision_chol.U, Z1)
        s2_1 = [rand(rng, InverseGamma(pf.cluster_shape, pf.cluster_scale)) for _ in 1:S]
        d1 = (; beta_draws = Z1 .+ pf.posterior_mean, σ2_b_draws = s2_1,
            log_σ2_b_draws = log.(s2_1), log_q = Float64[])
    end
    is_lognormal = fit.family === :lognormal
    d2 = is_lognormal ?
        _sample_lognormal_global_draws(inf, S, rng, use_t) :
        _sample_count_global_draws(inf, S, rng, use_t)

    η1_obs = X1_obs * d1.beta_draws
    η2_obs = off_res.mode === :zero ? X2_obs * d2.beta_draws :
        X2_obs * d2.beta_draws .+ off_res.values
    η1_pols = [X1_pols[j] * d1.beta_draws for j in 1:m]
    η2_pols = off_res.mode === :zero ?
        [X2_pols[j] * d2.beta_draws for j in 1:m] :
        [X2_pols[j] * d2.beta_draws .+ off_res.values for j in 1:m]

    # Stack [overall (1:m); presence (m+1:2m); intensity (2m+1:3m)]
    all_draws = Matrix{Float64}(undef, 3 * m, S)
    _accumulate_hurdle_draws!(all_draws, η1_obs, η2_obs, η1_pols, η2_pols,
        w, d1, d2, marginalize_random_effects, Val(fit.family))

    if correction === :psis
        log_ratios = Vector{Float64}(undef, S)
        @inbounds for s in 1:S
            lp1 = _marginal_cluster_logistic_log_posterior(pf.layout_raw, pf.prior,
                view(d1.beta_draws, :, s), d1.log_σ2_b_draws[s])
            lp2 = if is_lognormal
                _marginal_cluster_log_posterior(inf.stats_raw, inf.prior,
                    view(d2.beta_draws, :, s), d2.log_σ2_eps_draws[s], d2.log_σ2_b_draws[s])
            else
                _marginal_cluster_count_log_posterior(inf.layout_raw, inf.prior,
                    inf.family, true, view(d2.beta_draws, :, s),
                    d2.log_σ2_b_draws[s], d2.log_disp_draws[s])
            end
            log_ratios[s] = (lp1 - d1.log_q[s]) + (lp2 - d2.log_q[s])
        end
        pr = _psis_weighted_summary(all_draws, log_ratios; level = Float64(level), psis_backend)
        psis_diagnostics = (; pr.provenance..., passed = pr.passed, failures = pr.failures,
            khat = pr.khat, ess = pr.ess, max_mcse_to_sd = pr.max_mcse_to_sd)
        ov = _slice_hurdle_part(pr.mean, pr.sd, pr.lower, pr.upper, pr.mcse, pr.covariance, 1:m)
        ps = _slice_hurdle_part(pr.mean, pr.sd, pr.lower, pr.upper, pr.mcse, pr.covariance, (m + 1):(2 * m))
        it = _slice_hurdle_part(pr.mean, pr.sd, pr.lower, pr.upper, pr.mcse, pr.covariance, (2 * m + 1):(3 * m))
        metadata = (; fit_meta..., functional = :policy_vs_observed,
            factual_reference = :observed, target = target_kind, weighting, n_target,
            level = Float64(level), n_draws = S, correction,
            uncertainty = pr.passed ? :psis_refined_moments : :unavailable,
            intervals = pr.passed ? :pointwise : :unavailable,
            intervals_available = pr.passed, psis_diagnostics)
        return (; deltas = inp.deltas, mean = ov.mean, sd = ov.sd, lower = ov.lower, upper = ov.upper,
            mcse = ov.mcse, covariance = ov.covariance,
            overall = ov, presence = ps, intensity = it, metadata)
    end

    mc = _summarise_mc_draws(all_draws, Float64(level))
    ov = _slice_hurdle_part(mc.mean, mc.sd, mc.lower, mc.upper, mc.mcse, mc.covariance, 1:m)
    ps = _slice_hurdle_part(mc.mean, mc.sd, mc.lower, mc.upper, mc.mcse, mc.covariance, (m + 1):(2 * m))
    it = _slice_hurdle_part(mc.mean, mc.sd, mc.lower, mc.upper, mc.mcse, mc.covariance, (2 * m + 1):(3 * m))
    metadata = (; fit_meta..., functional = :policy_vs_observed,
        factual_reference = :observed, target = target_kind, weighting, n_target,
        level = Float64(level), n_draws = S, correction,
        uncertainty = :structured_laplace_vi, intervals = :pointwise, intervals_available = true)
    return (; deltas = inp.deltas, mean = ov.mean, sd = ov.sd, lower = ov.lower, upper = ov.upper,
        mcse = ov.mcse, covariance = ov.covariance,
        overall = ov, presence = ps, intensity = it, metadata)
end

"""
    posterior_predictive(fit::BayesianClusterHurdleFit, data::AbstractDataFrame;
        n_draws=200, offset=nothing, rng=Random.default_rng()) -> (; draws::Matrix{Float64}, summary::NamedTuple)

Draw posterior-predictive replicates `Y_rep` (`nrow(data) × n_draws`) from the
fitted two-part hierarchical hurdle model (Bernoulli-logit presence followed by
zero-truncated `:poisson`, zero-truncated `:nb2`, or `:lognormal` positive
intensity). Cluster random intercepts are drawn conditionally on `fit` for
observed clusters and from `Normal(0, σ_b²)` for unseen clusters.

`offset` supports the same forms as [`bayesian_policy_contrast`](@ref),
including `:empirical` to use `data[!, fit.offset]`.
`summary` reports observed vs posterior-predictive mean, zero-rate, quantiles
(`q05`, `q25`, `q50`, `q75`, `q95`, `q99`), and posterior predictive p-values.
"""
function posterior_predictive(fit::BayesianClusterHurdleFit, data::AbstractDataFrame;
        n_draws::Int = 200,
        offset::Union{Nothing, Real, Symbol, AbstractVector{<:Real}} = nothing,
        rng::AbstractRNG = Random.default_rng())
    fit.status === :converged || throw(ArgumentError("posterior prediction requires a converged fit (got $(fit.status))"))
    n_draws >= 1 || throw(ArgumentError("n_draws must be positive"))
    pf, inf = fit.presence_fit, fit.intensity_fit
    frame = _bayesian_predictor_frame(data, pf.treatment, pf.covariates)
    n = nrow(frame)
    n > 0 || throw(ArgumentError("data must contain at least one row"))
    off_res = _resolve_contrast_offset(fit.offset, data, offset)

    p1 = length(pf.posterior_mean)
    p2 = length(inf.posterior_mean)
    X1 = _bayesian_design(pf.schema, pf.basis, frame, pf.treatment, pf.covariates,
        frame[!, pf.treatment], p1; categorical_levels = pf.design_metadata.categorical_levels)
    X2 = _bayesian_design(inf.schema, inf.basis, frame, inf.treatment, inf.covariates,
        frame[!, inf.treatment], p2; categorical_levels = inf.design_metadata.categorical_levels)

    S = Int(n_draws)
    Z1 = randn(rng, p1, S)
    ldiv!(pf.block_state.beta_precision_chol.U, Z1)
    beta1_draws = Z1 .+ pf.posterior_mean
    σ2_b1_draws = [rand(rng, InverseGamma(pf.cluster_shape, pf.cluster_scale)) for _ in 1:S]

    is_lognormal = fit.family === :lognormal
    d2 = is_lognormal ?
        _sample_lognormal_global_draws(inf, S, rng, false) :
        _sample_count_global_draws(inf, S, rng, false)

    b1_mat = _sample_cluster_effects_for_data(
        pf.block_state, pf.layout_raw.cluster_levels, data, fit.cluster,
        beta1_draws, σ2_b1_draws, rng)
    inf_levels = is_lognormal ? inf.stats_raw.cluster_levels : inf.layout_raw.cluster_levels
    b2_mat = _sample_cluster_effects_for_data(
        inf.block_state, inf_levels, data, fit.cluster,
        d2.beta_draws, d2.σ2_b_draws, rng)

    η1 = X1 * beta1_draws .+ b1_mat
    η2 = off_res.mode === :zero ?
        (X2 * d2.beta_draws .+ b2_mat) :
        (X2 * d2.beta_draws .+ b2_mat .+ off_res.values)

    draws = Matrix{Float64}(undef, n, S)
    @inbounds for s in 1:S
        σ_ε = is_lognormal ? sqrt(max(0.0, d2.σ2_eps_draws[s])) : 0.0
        θs = (!is_lognormal && fit.family === :nb2) ? exp(d2.log_disp_draws[s]) : 1.0
        for i in 1:n
            p_i = _cl_logistic(η1[i, s])
            if rand(rng) >= p_i
                draws[i, s] = 0.0
            elseif is_lognormal
                draws[i, s] = exp(clamp(η2[i, s] + σ_ε * randn(rng), -20.0, 20.0))
            elseif fit.family === :poisson
                μ_i = exp(clamp(η2[i, s], -20.0, 20.0))
                draws[i, s] = _rand_zt_poisson(rng, μ_i)
            else
                μ_i = exp(clamp(η2[i, s], -20.0, 20.0))
                draws[i, s] = _rand_zt_nb2(rng, θs, μ_i)
            end
        end
    end

    summary = _posterior_predictive_summary(draws, data, fit.outcome)
    return (; draws, summary)
end

function _arm_design_matrix(fit, target::AbstractDataFrame, arm_val)
    df_arm = copy(target)
    raw_col = target[!, fit.treatment]
    T = Base.nonmissingtype(eltype(raw_col))
    if T <: Real && arm_val isa Real
        df_arm[!, fit.treatment] = fill(Float64(arm_val), nrow(target))
    else
        df_arm[!, fit.treatment] = fill(arm_val, nrow(target))
    end
    enc = _encode_bayesian_frame(df_arm)
    return fit.basis === nothing ?
        design_matrix(fit.schema, enc) :
        Matrix{Float64}(fit.basis(enc))
end

function _hurdle_arm_means_kernel!(
    mean_pr::Matrix{Float64},
    mean_in::Matrix{Float64},
    mean_ov::Matrix{Float64},
    j::Int,
    η1::Matrix{Float64},
    η2::Matrix{Float64},
    w::Vector{Float64},
    σ2_b1_draws::Vector{Float64},
    σ2_b2_draws::Vector{Float64},
    σ2_eps_draws::Vector{Float64},
    log_disp_draws::Vector{Float64},
    gh_x::Vector{Float64},
    gh_w::Vector{Float64},
    family::Symbol,
    marginalize_random_effects::Bool,
)
    n_target, S = size(η1)
    Q = length(gh_x)
    exp_gh_p = Vector{Float64}(undef, Q)
    exp_gh_i = Vector{Float64}(undef, Q)
    is_lognormal = family === :lognormal
    is_poisson   = family === :poisson
    min_mu = exp(-20.0)
    max_mu = exp(20.0)

    @inbounds for s in 1:S
        sb1 = marginalize_random_effects ? sqrt(max(0.0, σ2_b1_draws[s])) : 0.0
        sb2 = marginalize_random_effects ? sqrt(max(0.0, σ2_b2_draws[s])) : 0.0
        s_eps = is_lognormal ? sqrt(max(0.0, σ2_eps_draws[s])) : 0.0
        θs = (!is_lognormal && !is_poisson) ? exp(log_disp_draws[s]) : 1.0
        inv_θs = 1.0 / θs
        if sb1 > 0.0
            for q in 1:Q
                exp_gh_p[q] = exp(-sb1 * gh_x[q])
            end
        end
        if !is_lognormal && sb2 > 0.0
            for q in 1:Q
                exp_gh_i[q] = exp(sb2 * gh_x[q])
            end
        end
        ln_shift = 0.5 * (s_eps^2 + sb2^2)

        acc_pr = 0.0
        acc_in = 0.0
        acc_ov = 0.0
        for i in 1:n_target
            wi = w[i]
            η1_is = η1[i, s]
            p_i = if sb1 > 0.0
                e1 = exp(-clamp(η1_is, -30.0, 30.0))
                acc = 0.0
                for q in 1:Q
                    acc += gh_w[q] / (1.0 + e1 * exp_gh_p[q])
                end
                acc
            else
                _cl_logistic(η1_is)
            end

            η2_is = η2[i, s]
            μ_pos_i = if is_lognormal
                exp(clamp(η2_is + ln_shift, -20.0, 20.0))
            elseif is_poisson
                if sb2 > 0.0
                    e2 = exp(clamp(η2_is, -20.0, 20.0))
                    acc = 0.0
                    for q in 1:Q
                        μq = clamp(e2 * exp_gh_i[q], min_mu, max_mu)
                        acc += gh_w[q] * (μq / max(-expm1(-μq), 1e-12))
                    end
                    acc
                else
                    μq = exp(clamp(η2_is, -20.0, 20.0))
                    μq / max(-expm1(-μq), 1e-12)
                end
            else
                if sb2 > 0.0
                    e2 = exp(clamp(η2_is, -20.0, 20.0))
                    acc = 0.0
                    for q in 1:Q
                        μq = clamp(e2 * exp_gh_i[q], min_mu, max_mu)
                        p0 = exp(-θs * log1p(μq * inv_θs))
                        acc += gh_w[q] * (μq / max(1.0 - p0, 1e-12))
                    end
                    acc
                else
                    μq = exp(clamp(η2_is, -20.0, 20.0))
                    p0 = exp(-θs * log1p(μq * inv_θs))
                    μq / max(1.0 - p0, 1e-12)
                end
            end
            acc_pr += wi * p_i
            acc_in += wi * μ_pos_i
            acc_ov += wi * (p_i * μ_pos_i)
        end
        mean_pr[j, s] = acc_pr
        mean_in[j, s] = acc_in
        mean_ov[j, s] = acc_ov
    end
    return nothing
end

"""
    bayesian_arm_contrasts(fit::BayesianClusterHurdleFit, target::AbstractDataFrame;
        reference, arms=nothing, pairwise=false, contrasts=nothing, n_draws=2000, rng=Random.default_rng(),
        level=0.95, weighting=:individual, cluster=fit.cluster,
        marginalize_random_effects=true, offset=nothing) -> NamedTuple

Joint multi-arm marginal contrasts (`arm - reference`) evaluated on shared
posterior draws from a single multi-arm [`BayesianClusterHurdleFit`](@ref).

Accepts categorical (`String`, `Symbol`, `CategoricalValue`) or numeric
treatment columns in `fit`. Returns `arms`, `reference`, `contrast_labels`,
`arm_means`, `overall`, `presence`, `intensity` (each with `mean`, `sd`,
`lower`, `upper`, `mcse`, `covariance`), `draws`, and `metadata`.
"""
function bayesian_arm_contrasts(
    fit::BayesianClusterHurdleFit,
    target::AbstractDataFrame;
    reference,
    arms = nothing,
    pairwise::Bool = false,
    contrasts::Union{Nothing, AbstractVector} = nothing,
    n_draws::Integer = 2000,
    rng::AbstractRNG = Random.default_rng(),
    level::Real = 0.95,
    weighting::Symbol = :individual,
    cluster::Union{Nothing, Symbol} = fit.cluster,
    marginalize_random_effects::Bool = true,
    offset::Union{Nothing, Real, Symbol, AbstractVector{<:Real}} = nothing,
)
    fit.status === :converged || throw(ArgumentError("arm contrasts require a converged hurdle fit (got $(fit.status))"))
    n_draws >= 10 || throw(ArgumentError("n_draws must be >= 10; got $n_draws"))
    0.0 < level < 1.0 || throw(ArgumentError("level must be in (0, 1); got $level"))
    pf, inf = fit.presence_fit, fit.intensity_fit
    n_target = nrow(target)
    n_target >= 1 || throw(ArgumentError("target must be non-empty"))
    hasproperty(target, fit.treatment) ||
        throw(ArgumentError("target missing treatment column :$(fit.treatment)"))

    obs_levels = unique(collect(skipmissing(target[!, fit.treatment])))
    arm_list = arms === nothing ?
        [a for a in obs_levels if string(a) != string(reference)] :
        collect(arms)
    all_arms = vcat([reference], [a for a in arm_list if string(a) != string(reference)])

    contrast_pairs = if contrasts !== nothing
        !isempty(contrasts) || throw(ArgumentError("contrasts must be non-empty when supplied"))
        pairs = Tuple{Any, Any}[]
        for pr in contrasts
            length(pr) == 2 || throw(ArgumentError("each contrast must be a 2-tuple (a, b)"))
            a, b = pr[1], pr[2]
            any(x -> string(x) == string(a), all_arms) || push!(all_arms, a)
            any(x -> string(x) == string(b), all_arms) || push!(all_arms, b)
            push!(pairs, (a, b))
        end
        pairs
    elseif pairwise
        length(all_arms) >= 2 || throw(ArgumentError("at least two arms are required for pairwise contrasts"))
        [(all_arms[j], all_arms[i]) for i in 1:(length(all_arms) - 1) for j in (i + 1):length(all_arms)]
    else
        !isempty(arm_list) || throw(ArgumentError("at least one non-reference arm is required"))
        [(a, reference) for a in arm_list]
    end

    M = length(all_arms)
    C = length(contrast_pairs)
    arm_index = Dict(string(a) => idx for (idx, a) in enumerate(all_arms))
    contrast_labels = [Symbol(string(a), "_vs_", string(b)) for (a, b) in contrast_pairs]

    w = _target_row_weights(target, weighting, cluster)
    off_res = _resolve_contrast_offset(fit.offset, target, offset)
    X1_arms = [_arm_design_matrix(pf, target, a) for a in all_arms]
    X2_arms = [_arm_design_matrix(inf, target, a) for a in all_arms]

    S = Int(n_draws)
    p1 = length(pf.posterior_mean)
    Z1 = randn(rng, p1, S)
    ldiv!(pf.block_state.beta_precision_chol.U, Z1)
    beta1_draws = Z1 .+ pf.posterior_mean
    σ2_b1_draws = [rand(rng, InverseGamma(pf.cluster_shape, pf.cluster_scale)) for _ in 1:S]

    is_lognormal = fit.family === :lognormal
    d2 = is_lognormal ?
        _sample_lognormal_global_draws(inf, S, rng, false) :
        _sample_count_global_draws(inf, S, rng, false)

    mean_ov = Matrix{Float64}(undef, M, S)
    mean_pr = Matrix{Float64}(undef, M, S)
    mean_in = Matrix{Float64}(undef, M, S)
    gh_x, gh_w = _standard_normal_gh(15)

    σ2_b2_draws = collect(Float64, d2.σ2_b_draws)
    σ2_eps_draws = is_lognormal ? collect(Float64, d2.σ2_eps_draws) : Float64[]
    log_disp_draws = (!is_lognormal && fit.family === :nb2) ? collect(Float64, d2.log_disp_draws) : Float64[]
    beta2_draws = Matrix{Float64}(d2.beta_draws)

    for j in 1:M
        η1 = Matrix{Float64}(X1_arms[j] * beta1_draws)
        η2 = off_res.mode === :zero ?
            Matrix{Float64}(X2_arms[j] * beta2_draws) :
            Matrix{Float64}(X2_arms[j] * beta2_draws .+ off_res.values)
        _hurdle_arm_means_kernel!(
            mean_pr, mean_in, mean_ov, j, η1, η2, w,
            σ2_b1_draws, σ2_b2_draws, σ2_eps_draws, log_disp_draws,
            gh_x, gh_w, fit.family, marginalize_random_effects,
        )
    end

    c_ov = Matrix{Float64}(undef, C, S)
    c_pr = Matrix{Float64}(undef, C, S)
    c_in = Matrix{Float64}(undef, C, S)
    @inbounds for (k, (a, b)) in enumerate(contrast_pairs)
        ia = arm_index[string(a)]
        ib = arm_index[string(b)]
        for s in 1:S
            c_ov[k, s] = mean_ov[ia, s] - mean_ov[ib, s]
            c_pr[k, s] = mean_pr[ia, s] - mean_pr[ib, s]
            c_in[k, s] = mean_in[ia, s] - mean_in[ib, s]
        end
    end

    _part_sum(mat) = begin
        sm = _summarise_mc_draws(mat, Float64(level))
        cov_m = C == 1 ? reshape([var(vec(mat))], 1, 1) : cov(mat; dims = 2)
        prob_lt = [mean(view(mat, k, :) .< 0.0) for k in 1:C]
        prob_gt = [mean(view(mat, k, :) .> 0.0) for k in 1:C]
        (; mean = sm.mean, sd = sm.sd, lower = sm.lower, upper = sm.upper,
           mcse = sm.mcse, covariance = Matrix{Float64}(cov_m),
           prob_lt = prob_lt, prob_gt = prob_gt)
    end

    arm_ov_sm = _summarise_mc_draws(mean_ov, Float64(level))
    arm_pr_sm = _summarise_mc_draws(mean_pr, Float64(level))
    arm_in_sm = _summarise_mc_draws(mean_in, Float64(level))
    arm_means = (;
        arms = all_arms,
        overall = arm_ov_sm,
        presence = arm_pr_sm,
        intensity = arm_in_sm,
    )

    overall = _part_sum(c_ov)
    presence = _part_sum(c_pr)
    intensity = _part_sum(c_in)
    metadata = (;
        fit.metadata...,
        functional = :multi_arm_contrasts,
        reference = reference,
        arms = arm_list,
        weighting = weighting,
        n_target = n_target,
        n_draws = S,
        level = Float64(level),
        marginalize_random_effects = marginalize_random_effects,
        contrast_offset_mode = off_res.mode,
    )
    return (;
        arms = arm_list,
        reference = reference,
        contrast_labels = contrast_labels,
        contrast_pairs = contrast_pairs,
        arm_means = arm_means,
        overall = overall,
        presence = presence,
        intensity = intensity,
        draws = (; overall = c_ov, presence = c_pr, intensity = c_in),
        metadata = metadata,
    )
end
