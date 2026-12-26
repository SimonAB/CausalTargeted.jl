# SPDX-License-Identifier: MIT
# CausalDynamics.simulate_counterfactual_trajectories adapters for fitted
# CausalTargeted hierarchical cluster transition models (Issue #39).

function _rollout_update_lag!(df::DataFrame, lag_col::Union{Nothing, Symbol}, prev_state::AbstractVector{<:Real})
    if lag_col !== nothing
        df[!, lag_col] = Float64.(prev_state)
    end
    return df
end

function _rollout_cluster_effects(
    cluster_ids::AbstractVector,
    σ_b::Float64,
    rng::AbstractRNG,
)
    n = length(cluster_ids)
    σ_b <= 0.0 && return zeros(Float64, n)
    uniq = unique(cluster_ids)
    draws = Dict(c => σ_b * randn(rng) for c in uniq)
    return [draws[c] for c in cluster_ids]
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
using shared parameter and exogenous draws across arms.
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
    hasproperty(baseline_df, state_col) ||
        throw(ArgumentError("baseline_df missing state_col :$state_col"))
    hasproperty(baseline_df, fit.cluster) ||
        throw(ArgumentError("baseline_df missing cluster column :$(fit.cluster)"))
    n = nrow(baseline_df)
    p = length(fit.posterior_mean)
    L_cov = cholesky(Symmetric(fit.posterior_covariance)).L
    cluster_ids = collect(baseline_df[!, fit.cluster])
    baseline_state = Float64.(baseline_df[!, state_col])

    param_sampler = r -> begin
        β = fit.posterior_mean .+ L_cov * randn(r, p)
        σ2_b = rand(r, InverseGamma(fit.cluster_shape, fit.cluster_scale))
        σ2_eps = rand(r, InverseGamma(fit.residual_shape, fit.residual_scale))
        (; β, σ_b = marginalize_random_effects ? sqrt(max(0.0, σ2_b)) : 0.0,
           σ_eps = sqrt(max(0.0, σ2_eps)))
    end

    default_step = (state, arm_val, θ, k, arm_rng) -> begin
        df_k = copy(baseline_df)
        _rollout_update_lag!(df_k, lag_col, state)
        X_k = _arm_design_matrix(fit, df_k, arm_val)
        b_k = _rollout_cluster_effects(cluster_ids, θ.σ_b, arm_rng)
        return X_k * θ.β .+ b_k .+ θ.σ_eps .* randn(arm_rng, n)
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

Roll a fitted [`BayesianClusterHurdleFit`](@ref) transition model forward over
discrete steps ``k = 0, 1, \\dots, T`` under each intervention in `interventions`
using shared parameter and exogenous draws across arms.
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
    hasproperty(baseline_df, state_col) ||
        throw(ArgumentError("baseline_df missing state_col :$state_col"))
    hasproperty(baseline_df, fit.cluster) ||
        throw(ArgumentError("baseline_df missing cluster column :$(fit.cluster)"))
    pf, inf = fit.presence_fit, fit.intensity_fit
    n = nrow(baseline_df)
    p1 = length(pf.posterior_mean)
    cluster_ids = collect(baseline_df[!, fit.cluster])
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
        (; β1, β2,
           σ_b1 = marginalize_random_effects ? sqrt(max(0.0, σ2_b1)) : 0.0,
           σ_b2 = marginalize_random_effects ? sqrt(max(0.0, σ2_b2)) : 0.0,
           σ_eps, θ_disp)
    end

    default_step = (state, arm_val, θ, k, arm_rng) -> begin
        df_k = copy(baseline_df)
        _rollout_update_lag!(df_k, lag_col, state)
        X1_k = _arm_design_matrix(pf, df_k, arm_val)
        X2_k = _arm_design_matrix(inf, df_k, arm_val)
        b1_k = _rollout_cluster_effects(cluster_ids, θ.σ_b1, arm_rng)
        b2_k = _rollout_cluster_effects(cluster_ids, θ.σ_b2, arm_rng)
        η1 = X1_k * θ.β1 .+ b1_k
        η2 = off_res.mode === :zero ?
            (X2_k * θ.β2 .+ b2_k) :
            (X2_k * θ.β2 .+ b2_k .+ off_res.values)
        next_state = Vector{Float64}(undef, n)
        @inbounds for i in 1:n
            p_i = _cl_logistic(η1[i])
            u_pres = rand(arm_rng)
            z_int = randn(arm_rng)
            if u_pres < p_i
                if is_lognormal
                    next_state[i] = exp(clamp(η2[i] + θ.σ_eps * z_int, -20.0, 20.0))
                else
                    μ_i = exp(clamp(η2[i], -20.0, 20.0))
                    # Positive-truncated count draw via coupled uniform / fallback
                    next_state[i] = max(1.0, μ_i)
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
        context = (model = :bayesian_cluster_hurdle, family = fit.family, state_col = state_col),
    )
end
