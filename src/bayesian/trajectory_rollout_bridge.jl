# SPDX-License-Identifier: MIT
# CausalDynamics.simulate_counterfactual_trajectories adapters for fitted
# CausalTargeted hierarchical cluster transition models (Issue #39).

"""Create a private, serial design workspace per rollout for additive numeric lags."""
function _rollout_design(fit, baseline, lag_col, initial_state)
    frame = DataFrame(baseline)
    lag_col === nothing || (frame[!, lag_col] = copy(initial_state))
    schema = fit.schema
    lag_index = fit.basis === nothing ? findfirst(==(lag_col), schema.covariates) : nothing
    if fit.basis !== nothing || (!isnothing(lag_index) &&
            !(schema.terms[lag_index] isa StatsModels.ContinuousTerm))
        return function (state, arm)
            lag_col === nothing || (frame[!, lag_col] = copy(state))
            return _arm_design_matrix(fit, frame, arm)
        end
    end

    # The schema omits the intercept, which design_matrix prepends.
    lag_feature = findfirst(==(string(lag_col)), schema.feature_names)
    cache = Dict{Any, Matrix{Float64}}()
    return function (state, arm)
        X = get!(cache, arm) do
            _arm_design_matrix(fit, frame, arm)
        end
        if lag_index !== nothing && lag_col !== fit.treatment
            X[:, 1 + lag_feature] .= state
        end
        return X
    end
end

"""Index each baseline row by its site, preserving first appearance order."""
function _rollout_sites(cluster_ids)
    indices = Dict{eltype(cluster_ids), Int}()
    return [get!(indices, site, length(indices) + 1) for site in cluster_ids]
end

"""Sample one persistent intercept per new site for all visits and arms."""
function _rollout_cluster_effects(sites, σ_b, rng)
    σ_b == 0 && return zeros(length(sites))
    intercepts = σ_b .* randn(rng, maximum(sites))
    return intercepts[sites]
end

"""Invert the positive conditional survival function without subtracting nearly equal CDFs."""
function _rollout_positive_count(family, μ, θ, u)
    d = family === :poisson ? Poisson(μ) : NegativeBinomial(θ, θ / (θ + μ))
    positive_mass = ccdf(d, 0)
    positive_mass > 0 || throw(DomainError(μ, "positive count probability underflowed"))
    # At the left endpoint the unconditional inverse can return zero.
    return u == 0 ? 1 : cquantile(d, (1 - u) * positive_mass)
end

"""
    CausalDynamics.simulate_counterfactual_trajectories(
        fit::BayesianClusterGCompFit, baseline_df::AbstractDataFrame, interventions;
        horizon::Integer,
        state_col::Symbol = fit.outcome,
        lag_col::Union{Nothing, Symbol} = nothing,
        n_draws::Integer = 500,
        reference = nothing,
        level::Real = 0.95,
        rng::AbstractRNG = Random.default_rng(),
        step_fn = nothing,
        summary_fn = mean,
        marginalize_random_effects::Bool = true,
        pairing::Symbol = :shared_exogenous_rollout,
    ) -> CounterfactualTrajectoryRollout

Roll a fitted [`BayesianClusterGCompFit`](@ref) transition model forward over
discrete steps ``k = 0, 1, \\dots, T`` under each intervention in `interventions`
using shared parameter draws across arms. The built-in transition samples one
new random intercept per site and component for all visits and arms when
`marginalize_random_effects=true`, and sets it to zero otherwise. Innovations
are coupled by row and mechanism at each visit. A custom `step_fn` controls
its own coupling within each visit. A non-converged fit raises `ArgumentError`.
"""
function CausalDynamics.simulate_counterfactual_trajectories(
    fit::BayesianClusterGCompFit,
    baseline_df::AbstractDataFrame,
    interventions;
    horizon::Integer,
    state_col::Symbol = fit.outcome,
    lag_col::Union{Nothing, Symbol} = nothing,
    n_draws::Integer = 500,
    reference = nothing,
    level::Real = 0.95,
    rng::AbstractRNG = Random.default_rng(),
    step_fn::Union{Nothing, Function} = nothing,
    summary_fn::Function = Statistics.mean,
    marginalize_random_effects::Bool = true,
    pairing::Symbol = :shared_exogenous_rollout,
)
    fit.converged && fit.status === :converged ||
        throw(ArgumentError("trajectory rollout requires a converged fit (status $(fit.status))"))
    hasproperty(baseline_df, state_col) ||
        throw(ArgumentError("baseline_df missing state_col :$state_col"))
    hasproperty(baseline_df, fit.cluster) ||
        throw(ArgumentError("baseline_df missing cluster column :$(fit.cluster)"))
    n = nrow(baseline_df)
    p = length(fit.posterior_mean)
    L_cov = cholesky(Symmetric(fit.posterior_covariance)).L
    sites = _rollout_sites(baseline_df[!, fit.cluster])
    baseline_state = Float64.(baseline_df[!, state_col])

    param_sampler = r -> begin
        β = fit.posterior_mean .+ L_cov * randn(r, p)
        σ2_b = rand(r, InverseGamma(fit.cluster_shape, fit.cluster_scale))
        σ2_eps = rand(r, InverseGamma(fit.residual_shape, fit.residual_scale))
        σ_b = marginalize_random_effects ? sqrt(σ2_b) : 0.0
        b = _rollout_cluster_effects(sites, σ_b, r)
        (; β, σ_b, b,
           σ_eps = sqrt(max(0.0, σ2_eps)))
    end

    design = _rollout_design(fit, baseline_df, lag_col, baseline_state)
    default_step = (state, arm_val, θ, k, arm_rng) -> begin
        X = design(state, arm_val)
        return X * θ.β .+ θ.b .+ θ.σ_eps .* randn(arm_rng, n)
    end

    return CausalDynamics.simulate_counterfactual_trajectories(
        param_sampler, baseline_state, interventions;
        horizon = horizon,
        step_fn = step_fn === nothing ? default_step : step_fn,
        summary_fn = summary_fn,
        n_draws = n_draws,
        reference = reference,
        level = level,
        rng = rng,
        pairing = pairing,
        _innovation_schedule = step_fn === nothing ? :unit_mechanism : :step_seed_replay,
        context = (model = :bayesian_cluster_gcomp, state_col = state_col),
    )
end

"""
    CausalDynamics.simulate_counterfactual_trajectories(
        fit::BayesianClusterHurdleFit, baseline_df::AbstractDataFrame, interventions;
        horizon::Integer,
        state_col::Symbol = fit.outcome,
        lag_col::Union{Nothing, Symbol} = nothing,
        n_draws::Integer = 500,
        reference = nothing,
        level::Real = 0.95,
        rng::AbstractRNG = Random.default_rng(),
        step_fn = nothing,
        summary_fn = mean,
        marginalize_random_effects::Bool = true,
        offset = nothing,
        pairing::Symbol = :shared_exogenous_rollout,
    ) -> CounterfactualTrajectoryRollout

For positive counts, a common uniform per row and visit selects a quantile
of the zero-truncated Poisson or NB2 distribution, even when the other arm
has no event. The summary can average integer draws across individuals.

Roll a fitted [`BayesianClusterHurdleFit`](@ref) transition model forward over
discrete steps ``k = 0, 1, \\dots, T`` under each intervention in `interventions`
using shared parameter draws across arms. The built-in transition samples one
new random intercept per site and component for all visits and arms when
`marginalize_random_effects=true`, and sets it to zero otherwise. Innovations
are coupled by row and mechanism at each visit. A custom `step_fn` controls
its own coupling within each visit. A non-converged fit raises `ArgumentError`.
"""
function CausalDynamics.simulate_counterfactual_trajectories(
    fit::BayesianClusterHurdleFit,
    baseline_df::AbstractDataFrame,
    interventions;
    horizon::Integer,
    state_col::Symbol = fit.outcome,
    lag_col::Union{Nothing, Symbol} = nothing,
    n_draws::Integer = 500,
    reference = nothing,
    level::Real = 0.95,
    rng::AbstractRNG = Random.default_rng(),
    step_fn::Union{Nothing, Function} = nothing,
    summary_fn::Function = Statistics.mean,
    marginalize_random_effects::Bool = true,
    offset::Union{Nothing, Real, Symbol, AbstractVector{<:Real}} = nothing,
    pairing::Symbol = :shared_exogenous_rollout,
)
    fit.converged && fit.status === :converged ||
        throw(ArgumentError("trajectory rollout requires a converged fit (status $(fit.status))"))
    hasproperty(baseline_df, state_col) ||
        throw(ArgumentError("baseline_df missing state_col :$state_col"))
    hasproperty(baseline_df, fit.cluster) ||
        throw(ArgumentError("baseline_df missing cluster column :$(fit.cluster)"))
    pf, inf = fit.presence_fit, fit.intensity_fit
    n = nrow(baseline_df)
    p1 = length(pf.posterior_mean)
    sites = _rollout_sites(baseline_df[!, fit.cluster])
    baseline_state = Float64.(baseline_df[!, state_col])
    off_res = _resolve_contrast_offset(fit.offset, baseline_df, offset)
    is_lognormal = fit.family === :lognormal

    param_sampler = r -> begin
        z1 = randn(r, p1)
        ldiv!(pf.block_state.beta_precision_chol.U, z1)
        β1 = z1 .+ pf.posterior_mean
        σ2_b1 = rand(r, InverseGamma(pf.cluster_shape, pf.cluster_scale))
        d2 = is_lognormal ?
            _sample_lognormal_global_draws(inf, 1, r, false) :
            _sample_count_global_draws(inf, 1, r, false)
        β2 = vec(d2.beta_draws)
        σ2_b2 = d2.σ2_b_draws[1]
        σ_eps = is_lognormal ? sqrt(max(0.0, d2.σ2_eps_draws[1])) : 0.0
        θ_disp = (!is_lognormal && fit.family === :nb2) ? exp(d2.log_disp_draws[1]) : 1.0
        σ_b1 = marginalize_random_effects ? sqrt(σ2_b1) : 0.0
        σ_b2 = marginalize_random_effects ? sqrt(σ2_b2) : 0.0
        b1 = _rollout_cluster_effects(sites, σ_b1, r)
        b2 = _rollout_cluster_effects(sites, σ_b2, r)
        (; β1, β2, σ_b1, σ_b2, b1, b2, σ_eps, θ_disp)
    end

    presence = _rollout_design(pf, baseline_df, lag_col, baseline_state)
    intensity = _rollout_design(inf, baseline_df, lag_col, baseline_state)
    default_step = (state, arm_val, θ, k, arm_rng) -> begin
        η1 = presence(state, arm_val) * θ.β1 .+ θ.b1
        η2 = intensity(state, arm_val) * θ.β2 .+ θ.b2
        off_res.mode === :zero || (η2 .+= off_res.values)
        next_state = Vector{Float64}(undef, n)
        @inbounds for i in 1:n
            p_i = _cl_logistic(η1[i])
            u_pres = rand(arm_rng)
            innovation = is_lognormal ? randn(arm_rng) : rand(arm_rng)
            if u_pres < p_i
                if is_lognormal
                    next_state[i] = exp(clamp(η2[i] + θ.σ_eps * innovation, -20.0, 20.0))
                else
                    μ_i = exp(clamp(η2[i], -20.0, 20.0))
                    next_state[i] = _rollout_positive_count(fit.family, μ_i, θ.θ_disp, innovation)
                end
            else
                next_state[i] = 0.0
            end
        end
        return next_state
    end

    return CausalDynamics.simulate_counterfactual_trajectories(
        param_sampler, baseline_state, interventions;
        horizon = horizon,
        step_fn = step_fn === nothing ? default_step : step_fn,
        summary_fn = summary_fn,
        n_draws = n_draws,
        reference = reference,
        level = level,
        rng = rng,
        pairing = pairing,
        _innovation_schedule = step_fn === nothing ? :unit_mechanism : :step_seed_replay,
        context = (model = :bayesian_cluster_hurdle, family = fit.family, state_col = state_col),
    )
end
