using CausalTargeted
using DataFrames
using Distributions
using LinearAlgebra
using PSIS
using StableRNGs
using Statistics
using Test

@testset "Effort/rate offset support in Bayesian cluster count and hurdle models" begin
    default_count_prior(p::Int = 3) = ClusterCountPrior(;
        mean = zeros(p),
        covariance = 4.0 .* Matrix{Float64}(I, p, p),
        cluster_shape = 2.5,
        cluster_scale = 0.5,
        log_dispersion_mean = 0.0,
        log_dispersion_sd = 1.5,
    )

    default_hurdle_prior(p::Int = 3) = ClusterHurdlePrior(;
        presence = ClusterLogisticPrior(;
            mean = zeros(p),
            covariance = 4.0 .* Matrix{Float64}(I, p, p),
            cluster_shape = 2.5,
            cluster_scale = 0.5,
        ),
        intensity = default_count_prior(p),
    )

    function simulate_count_with_effort(
        rng,
        cluster_sizes::AbstractVector{Int};
        family::Symbol = :poisson,
        θ::Real = 2.5,
        σ_b::Real = 0.35,
        β::AbstractVector{<:Real} = [-0.4, 0.7, -0.35],
    )
        K = length(cluster_sizes)
        N = sum(cluster_sizes)
        cluster = Vector{String}(undef, N)
        W = Vector{Float64}(undef, N)
        A = Vector{Float64}(undef, N)
        effort = Vector{Float64}(undef, N)
        log_effort = Vector{Float64}(undef, N)
        Y = Vector{Int}(undef, N)
        idx = 0
        for k in 1:K
            b_k = Float64(σ_b) * randn(rng)
            cid = "c$k"
            for _ in 1:cluster_sizes[k]
                idx += 1
                w = randn(rng)
                a = clamp(0.3 * w + 0.7 * randn(rng), -2.5, 2.5)
                eff = 0.5 + 7.5 * rand(rng)
                le = log(eff)
                μ = exp(clamp(β[1] + β[2] * a + β[3] * w + b_k + le, -6.0, 6.0))
                y = if family === :poisson
                    rand(rng, Poisson(μ))
                else
                    p_nb = Float64(θ) / (Float64(θ) + μ)
                    rand(rng, NegativeBinomial(Float64(θ), p_nb))
                end
                cluster[idx] = cid
                W[idx] = w
                A[idx] = a
                effort[idx] = eff
                log_effort[idx] = le
                Y[idx] = y
            end
        end
        return DataFrame(; cluster, A, W, effort, log_effort, Y)
    end

    function simulate_hurdle_with_effort(
        rng,
        cluster_sizes::AbstractVector{Int};
        family::Symbol = :nb2,
        θ::Real = 2.2,
        σ_b1::Real = 0.4,
        σ_b2::Real = 0.3,
        β1::AbstractVector{<:Real} = [0.4, 0.75, -0.35],
        β2::AbstractVector{<:Real} = [-0.2, 0.65, -0.3],
    )
        K = length(cluster_sizes)
        N = sum(cluster_sizes)
        cluster = Vector{String}(undef, N)
        W = Vector{Float64}(undef, N)
        A = Vector{Float64}(undef, N)
        effort = Vector{Float64}(undef, N)
        log_effort = Vector{Float64}(undef, N)
        Y = Vector{Int}(undef, N)
        idx = 0
        for k in 1:K
            b1 = Float64(σ_b1) * randn(rng)
            b2 = Float64(σ_b2) * randn(rng)
            cid = "h$k"
            for _ in 1:cluster_sizes[k]
                idx += 1
                w = randn(rng)
                a = clamp(0.3 * w + 0.7 * randn(rng), -2.5, 2.5)
                eff = 0.6 + 6.0 * rand(rng)
                le = log(eff)
                η1 = β1[1] + β1[2] * a + β1[3] * w + b1
                present = rand(rng) < (1.0 / (1.0 + exp(-η1)))
                y = 0
                if present
                    μ = exp(clamp(β2[1] + β2[2] * a + β2[3] * w + b2 + le, -4.0, 5.0))
                    while y == 0
                        y = if family === :poisson
                            rand(rng, Poisson(μ))
                        else
                            p_nb = Float64(θ) / (Float64(θ) + μ)
                            rand(rng, NegativeBinomial(Float64(θ), p_nb))
                        end
                    end
                end
                cluster[idx] = cid
                W[idx] = w
                A[idx] = a
                effort[idx] = eff
                log_effort[idx] = le
                Y[idx] = y
            end
        end
        return DataFrame(; cluster, A, W, effort, log_effort, Y)
    end

    @testset "1. Backwards compatibility: offset=nothing matches zero offset identically" begin
        prior_c = default_count_prior(3)
        prior_h = default_hurdle_prior(3)
        policy = smooth_bounded_logit_shift_policy(-3.5, 3.5)

        df_c = simulate_count_with_effort(StableRNG(6101), fill(8, 10); family = :nb2)
        z_vec = zeros(nrow(df_c))

        fit_none = fit_bayesian_cluster_count(df_c, :Y, :A, [:W]; cluster = :cluster, prior = prior_c, family = :nb2)
        fit_zero = fit_bayesian_cluster_count(df_c, :Y, :A, [:W]; cluster = :cluster, prior = prior_c, family = :nb2, offset = z_vec)

        @test fit_none.offset === nothing
        @test fit_none.metadata.has_offset == false
        @test fit_none.metadata.offset_source === :none
        @test fit_zero.offset === nothing
        @test fit_zero.metadata.has_offset == true
        @test fit_zero.metadata.offset_source === :vector
        @test fit_none.posterior_mean == fit_zero.posterior_mean
        @test fit_none.posterior_covariance == fit_zero.posterior_covariance
        @test fit_none.cluster_mean == fit_zero.cluster_mean
        @test fit_none.log_dispersion_mean == fit_zero.log_dispersion_mean

        res_none = bayesian_policy_contrast(fit_none, df_c, policy; deltas = [-0.4, 0.5], n_draws = 500, rng = StableRNG(6102))
        res_zero = bayesian_policy_contrast(fit_zero, df_c, policy; deltas = [-0.4, 0.5], n_draws = 500, rng = StableRNG(6102), offset = 0.0)
        @test res_none.mean == res_zero.mean
        @test res_none.sd == res_zero.sd
        @test res_none.lower == res_zero.lower
        @test res_none.upper == res_zero.upper

        df_h = simulate_hurdle_with_effort(StableRNG(6103), fill(8, 12); family = :nb2)
        z_h = zeros(nrow(df_h))
        fit_h_none = fit_bayesian_cluster_hurdle(df_h, :Y, :A, [:W]; cluster = :cluster, prior = prior_h, family = :nb2)
        fit_h_zero = fit_bayesian_cluster_hurdle(df_h, :Y, :A, [:W]; cluster = :cluster, prior = prior_h, family = :nb2, offset = z_h)

        @test fit_h_none.offset === nothing
        @test fit_h_none.metadata.has_offset == false
        @test fit_h_none.presence_fit.posterior_mean == fit_h_zero.presence_fit.posterior_mean
        @test fit_h_none.intensity_fit.posterior_mean == fit_h_zero.intensity_fit.posterior_mean

        res_h_none = bayesian_policy_contrast(fit_h_none, df_h, policy; deltas = [-0.4, 0.5], n_draws = 500, rng = StableRNG(6104))
        res_h_zero = bayesian_policy_contrast(fit_h_zero, df_h, policy; deltas = [-0.4, 0.5], n_draws = 500, rng = StableRNG(6104), offset = 0.0)
        @test res_h_none.overall.mean == res_h_zero.overall.mean
        @test res_h_none.presence.mean == res_h_zero.presence.mean
        @test res_h_none.intensity.mean == res_h_zero.intensity.mean
    end

    @testset "2. Rate recovery & scaling in fit_bayesian_cluster_count with offset" begin
        prior = default_count_prior(3)
        policy = smooth_bounded_logit_shift_policy(-3.5, 3.5)
        β_true = [-0.4, 0.7, -0.35]

        for (idx, family) in enumerate((:poisson, :nb2))
            df = simulate_count_with_effort(
                StableRNG(6200 + idx), fill(14, 18);
                family, θ = 2.5, σ_b = 0.3, β = β_true,
            )

            fit_col = fit_bayesian_cluster_count(
                df, :Y, :A, [:W]; cluster = :cluster, prior, family, offset = :log_effort,
            )
            fit_vec = fit_bayesian_cluster_count(
                df, :Y, :A, [:W]; cluster = :cluster, prior, family, offset = df.log_effort,
            )
            fit_no_off = fit_bayesian_cluster_count(
                df, :Y, :A, [:W]; cluster = :cluster, prior, family,
            )

            @test fit_col.converged && fit_vec.converged
            @test fit_col.offset === :log_effort
            @test fit_col.metadata.has_offset == true
            @test fit_col.metadata.offset_source === :column
            @test fit_col.metadata.offset_column === :log_effort
            @test fit_col.posterior_mean ≈ fit_vec.posterior_mean atol = 1e-12
            @test fit_col.posterior_covariance ≈ fit_vec.posterior_covariance atol = 1e-12

            # Rate parameters recovered accurately; un-offset intercept shifted by ~mean(log_effort)
            @test abs(fit_col.posterior_mean[1] - β_true[1]) < 0.25
            @test abs(fit_col.posterior_mean[2] - β_true[2]) < 0.2
            @test abs(fit_col.posterior_mean[3] - β_true[3]) < 0.2
            @test fit_no_off.posterior_mean[1] - fit_col.posterior_mean[1] > 0.8

            # Contrasts at observed effort vs unit effort (offset=0.0) vs scaled effort (log(4.0))
            res_obs = bayesian_policy_contrast(
                fit_col, df, policy; deltas = [0.5], n_draws = 800, rng = StableRNG(6210 + idx),
            )
            res_unit = bayesian_policy_contrast(
                fit_col, df, policy; deltas = [0.5], n_draws = 800, rng = StableRNG(6210 + idx),
                offset = 0.0,
            )
            res_4x = bayesian_policy_contrast(
                fit_col, df, policy; deltas = [0.5], n_draws = 800, rng = StableRNG(6210 + idx),
                offset = log(4.0),
            )
            @test res_obs.metadata.contrast_offset_mode === :target_column
            @test res_obs.metadata.contrast_offset_column === :log_effort
            @test res_obs.metadata.offset_column === :log_effort
            @test res_unit.metadata.contrast_offset_mode === :zero
            @test res_4x.metadata.contrast_offset_mode === :constant
            @test res_4x.mean[1] ≈ 4.0 * res_unit.mean[1] rtol = 1e-10
            @test res_4x.sd[1] ≈ 4.0 * res_unit.sd[1] rtol = 1e-10

            # Omitting offset column on target defaults to unit effort (0.0)
            df_no_off_col = select(df, Not([:effort, :log_effort]))
            res_default_unit = bayesian_policy_contrast(
                fit_col, df_no_off_col, policy; deltas = [0.5], n_draws = 800, rng = StableRNG(6210 + idx),
            )
            @test res_default_unit.mean ≈ res_unit.mean atol = 1e-12

            # PSIS refinement works with offset
            res_psis = bayesian_policy_contrast(
                fit_col, df, policy; deltas = [0.5], n_draws = 1500, rng = StableRNG(6220 + idx),
                correction = :psis, offset = 0.0,
            )
            @test res_psis.metadata.intervals_available == true
            @test res_psis.metadata.uncertainty === :psis_refined_moments
            @test res_psis.lower[1] < res_psis.mean[1] < res_psis.upper[1]
        end
    end

    @testset "3. Rate recovery & binary presence invariance in fit_bayesian_cluster_hurdle" begin
        prior_h = default_hurdle_prior(3)
        policy = smooth_bounded_logit_shift_policy(-3.5, 3.5)
        β1_true = [0.4, 0.75, -0.35]
        β2_true = [-0.2, 0.65, -0.3]

        for (idx, family) in enumerate((:poisson, :nb2))
            df = simulate_hurdle_with_effort(
                StableRNG(6300 + idx), fill(14, 18);
                family, θ = 2.2, σ_b1 = 0.35, σ_b2 = 0.25, β1 = β1_true, β2 = β2_true,
            )
            fit_h_off = fit_bayesian_cluster_hurdle(
                df, :Y, :A, [:W]; cluster = :cluster, prior = prior_h, family, offset = :log_effort,
            )
            fit_h_vec = fit_bayesian_cluster_hurdle(
                df, :Y, :A, [:W]; cluster = :cluster, prior = prior_h, family, offset = df.log_effort,
            )
            fit_h_no = fit_bayesian_cluster_hurdle(
                df, :Y, :A, [:W]; cluster = :cluster, prior = prior_h, family,
            )

            @test fit_h_off.converged && fit_h_vec.converged
            @test fit_h_off.offset === :log_effort
            @test fit_h_off.metadata.has_offset == true
            @test fit_h_off.metadata.offset_column === :log_effort

            # Presence part is completely unaffected by offset
            @test fit_h_off.presence_fit.posterior_mean == fit_h_no.presence_fit.posterior_mean
            @test fit_h_off.presence_fit.posterior_covariance == fit_h_no.presence_fit.posterior_covariance

            # Intensity part matches vector offset and recovers true positive rate intercept
            @test fit_h_off.intensity_fit.posterior_mean ≈ fit_h_vec.intensity_fit.posterior_mean atol = 1e-12
            @test abs(fit_h_off.intensity_fit.posterior_mean[1] - β2_true[1]) < 0.35
            @test abs(fit_h_off.intensity_fit.posterior_mean[2] - β2_true[2]) < 0.25
            @test fit_h_no.intensity_fit.posterior_mean[1] - fit_h_off.intensity_fit.posterior_mean[1] > 0.7

            # Contrast: presence stays identical across offsets, intensity & overall increase with offset
            res_u = bayesian_policy_contrast(
                fit_h_off, df, policy; deltas = [0.6], n_draws = 800, rng = StableRNG(6310 + idx),
                offset = 0.0,
            )
            res_3x = bayesian_policy_contrast(
                fit_h_off, df, policy; deltas = [0.6], n_draws = 800, rng = StableRNG(6310 + idx),
                offset = log(3.0),
            )
            @test res_u.presence.mean ≈ res_3x.presence.mean atol = 1e-12
            @test res_u.presence.sd ≈ res_3x.presence.sd atol = 1e-12
            @test res_3x.intensity.mean[1] > res_u.intensity.mean[1] > 0.0
            @test res_3x.overall.mean[1] > res_u.overall.mean[1] > 0.0

            # PSIS on hurdle with offset
            res_psis = bayesian_policy_contrast(
                fit_h_off, df, policy; deltas = [0.6], n_draws = 3000, rng = StableRNG(6320 + idx),
                correction = :psis, offset = 0.0,
            )
            @test res_psis.metadata.intervals_available == true
            @test res_psis.metadata.uncertainty === :psis_refined_moments
        end

        # Vector offset with handle_missing = :mar subsets properly to observed/positive rows
        df_mar = simulate_hurdle_with_effort(StableRNG(6350), fill(10, 10); family = :poisson)
        df_mar.Y = Vector{Union{Missing, Int}}(df_mar.Y)
        df_mar.Y[1] = missing
        df_mar.Y[12] = missing
        fit_mar_col = fit_bayesian_cluster_hurdle(
            df_mar, :Y, :A, [:W]; cluster = :cluster, prior = prior_h, family = :poisson,
            handle_missing = :mar, offset = :log_effort,
        )
        fit_mar_vec = fit_bayesian_cluster_hurdle(
            df_mar, :Y, :A, [:W]; cluster = :cluster, prior = prior_h, family = :poisson,
            handle_missing = :mar, offset = df_mar.log_effort,
        )
        @test fit_mar_col.intensity_fit.posterior_mean ≈ fit_mar_vec.intensity_fit.posterior_mean atol = 1e-12
    end

    @testset "4. Offset validation errors" begin
        prior_c = default_count_prior(3)
        prior_h = default_hurdle_prior(3)
        df = simulate_hurdle_with_effort(StableRNG(6401), fill(6, 8); family = :poisson)
        policy = smooth_bounded_logit_shift_policy(-3.0, 3.0)

        @test_throws ArgumentError fit_bayesian_cluster_count(
            df, :Y, :A, [:W]; cluster = :cluster, prior = prior_c, offset = :missing_col,
        )
        @test_throws ArgumentError fit_bayesian_cluster_count(
            df, :Y, :A, [:W]; cluster = :cluster, prior = prior_c, offset = :W,
        )
        @test_throws DimensionMismatch fit_bayesian_cluster_count(
            df, :Y, :A, [:W]; cluster = :cluster, prior = prior_c, offset = zeros(5),
        )

        bad_vec = copy(df.log_effort)
        bad_vec[1] = NaN
        @test_throws ArgumentError fit_bayesian_cluster_count(
            df, :Y, :A, [:W]; cluster = :cluster, prior = prior_c, offset = bad_vec,
        )
        @test_throws ArgumentError fit_bayesian_cluster_hurdle(
            df, :Y, :A, [:W]; cluster = :cluster, prior = prior_h, offset = bad_vec,
        )

        df_miss_off = copy(df)
        df_miss_off.log_effort = Vector{Union{Missing, Float64}}(df.log_effort)
        df_miss_off.log_effort[2] = missing
        @test_throws ArgumentError fit_bayesian_cluster_count(
            df_miss_off, :Y, :A, [:W]; cluster = :cluster, prior = prior_c, offset = :log_effort,
        )
        @test_throws ArgumentError fit_bayesian_cluster_hurdle(
            df_miss_off, :Y, :A, [:W]; cluster = :cluster, prior = prior_h, offset = :log_effort,
        )

        fit_ok = fit_bayesian_cluster_count(
            df, :Y, :A, [:W]; cluster = :cluster, prior = prior_c, offset = :log_effort,
        )
        @test_throws ArgumentError bayesian_policy_contrast(
            fit_ok, df, policy; deltas = [0.5], offset = Inf,
        )
        @test_throws DimensionMismatch bayesian_policy_contrast(
            fit_ok, df, policy; deltas = [0.5], offset = zeros(3),
        )
    end
end
