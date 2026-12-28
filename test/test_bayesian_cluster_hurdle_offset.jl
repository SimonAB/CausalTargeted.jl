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

            # Reproduce the original PSIS.jl calibration explicitly. The built-in
            # smoother can cross the MCSE gate on the same NB2 draws.
            if family === :nb2
                default = bayesian_policy_contrast(fit_h_off, df, policy;
                    deltas=[0.6], n_draws=3000, rng=StableRNG(6320 + idx),
                    correction=:psis, offset=0.0)
                diag = default.metadata.psis_diagnostics
                @test diag.backend === :builtin
                @test (:mcse_exceeded in diag.failures) == (diag.max_mcse_to_sd > diag.mcse_sd_max)
                @test default.metadata.intervals_available == isempty(diag.failures)
                if !diag.passed
                    @test all(isnan, default.lower) && all(isnan, default.covariance)
                end
            end
            res_psis = bayesian_policy_contrast(
                fit_h_off, df, policy; deltas = [0.6], n_draws = 3000, rng = StableRNG(6320 + idx),
                correction = :psis, psis_backend = :psisjl, offset = 0.0,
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

    default_lognormal_hurdle_prior(p::Int = 3) = ClusterHurdlePrior(;
        presence = ClusterLogisticPrior(;
            mean = zeros(p),
            covariance = 4.0 .* Matrix{Float64}(I, p, p),
            cluster_shape = 2.5,
            cluster_scale = 0.5,
        ),
        intensity = ClusterGaussianPrior(;
            mean = zeros(p),
            covariance = 4.0 .* Matrix{Float64}(I, p, p),
            residual_shape = 2.5,
            residual_scale = 1.0,
            cluster_shape = 2.5,
            cluster_scale = 0.5,
        ),
    )

    function simulate_lognormal_hurdle(
        rng,
        cluster_sizes::AbstractVector{Int};
        σ_b1::Real = 0.35,
        σ_b2::Real = 0.35,
        σ_ε::Real = 0.9,
        β1::AbstractVector{<:Real} = [0.4, 0.75, -0.35],
        β2::AbstractVector{<:Real} = [1.5, 0.65, -0.3],
        with_effort::Bool = true,
        integer_counts::Bool = true,
    )
        K = length(cluster_sizes)
        N = sum(cluster_sizes)
        cluster = Vector{String}(undef, N)
        W = Vector{Float64}(undef, N)
        A = Vector{Float64}(undef, N)
        effort = Vector{Float64}(undef, N)
        log_effort = Vector{Float64}(undef, N)
        Y = integer_counts ? Vector{Int}(undef, N) : Vector{Float64}(undef, N)
        idx = 0
        for k in 1:K
            b1 = Float64(σ_b1) * randn(rng)
            b2 = Float64(σ_b2) * randn(rng)
            cid = "ln$k"
            for _ in 1:cluster_sizes[k]
                idx += 1
                w = randn(rng)
                a = clamp(0.3 * w + 0.7 * randn(rng), -2.5, 2.5)
                eff = with_effort ? (0.6 + 5.0 * rand(rng)) : 1.0
                le = log(eff)
                η1 = β1[1] + β1[2] * a + β1[3] * w + b1
                present = rand(rng) < (1.0 / (1.0 + exp(-η1)))
                y_val = if !present
                    integer_counts ? 0 : 0.0
                else
                    ly = clamp(β2[1] + β2[2] * a + β2[3] * w + b2 + le + Float64(σ_ε) * randn(rng), -12.0, 14.0)
                    integer_counts ? max(1, round(Int, exp(ly))) : exp(ly)
                end
                cluster[idx] = cid
                W[idx] = w
                A[idx] = a
                effort[idx] = eff
                log_effort[idx] = le
                Y[idx] = y_val
            end
        end
        return DataFrame(; cluster, A, W, effort, log_effort, Y)
    end

    @testset "5. Log-normal hurdle (family = :lognormal) with and without offset" begin
        prior_ln = default_lognormal_hurdle_prior(3)
        prior_cnt = default_hurdle_prior(3)
        policy = smooth_bounded_logit_shift_policy(-3.5, 3.5)

        # Backwards compatibility: offset=nothing vs zero offset vector (no-effort continuous hurdle)
        df_cont = simulate_lognormal_hurdle(
            StableRNG(7001), fill(10, 14);
            σ_ε = 0.7, with_effort = false, integer_counts = false,
        )
        z_vec = zeros(nrow(df_cont))
        fit_ln_none = fit_bayesian_cluster_hurdle(
            df_cont, :Y, :A, [:W]; cluster = :cluster, prior = prior_ln, family = :lognormal,
        )
        fit_ln_zero = fit_bayesian_cluster_hurdle(
            df_cont, :Y, :A, [:W]; cluster = :cluster, prior = prior_ln, family = :lognormal, offset = z_vec,
        )
        @test fit_ln_none.converged && fit_ln_zero.converged
        @test fit_ln_none.intensity_fit isa BayesianClusterGCompFit
        @test fit_ln_none.metadata.likelihood === :hierarchical_hurdle_lognormal
        @test fit_ln_none.offset === nothing
        @test fit_ln_none.metadata.has_offset == false
        @test fit_ln_zero.metadata.has_offset == true
        @test fit_ln_zero.metadata.offset_source === :vector
        @test fit_ln_none.presence_fit.posterior_mean == fit_ln_zero.presence_fit.posterior_mean
        @test fit_ln_none.intensity_fit.posterior_mean == fit_ln_zero.intensity_fit.posterior_mean

        res_ln_none = bayesian_policy_contrast(
            fit_ln_none, df_cont, policy; deltas = [-0.5, 0.6], n_draws = 800, rng = StableRNG(7002),
        )
        res_ln_zero = bayesian_policy_contrast(
            fit_ln_zero, df_cont, policy; deltas = [-0.5, 0.6], n_draws = 800, rng = StableRNG(7002), offset = 0.0,
        )
        @test res_ln_none.mean ≈ res_ln_none.overall.mean
        @test res_ln_none.overall.mean == res_ln_zero.overall.mean
        @test res_ln_none.presence.mean == res_ln_zero.presence.mean
        @test res_ln_none.intensity.mean == res_ln_zero.intensity.mean
        for part in (res_ln_none.overall, res_ln_none.presence, res_ln_none.intensity)
            @test all(isfinite, part.mean)
            @test all(>(0), part.sd)
            @test all(part.lower .< part.mean .< part.upper)
            @test issymmetric(part.covariance)
            @test all(>=(-1e-12), eigvals(Symmetric(part.covariance)))
        end

        # Marginalizing random effects increases intensity expectation relative to conditional b2 = 0
        res_ln_cond = bayesian_policy_contrast(
            fit_ln_none, df_cont, policy; deltas = [0.6], n_draws = 800, rng = StableRNG(7002),
            marginalize_random_effects = false,
        )
        @test res_ln_cond.metadata.target === :fixed_cohort_conditional_b0
        @test res_ln_none.metadata.target === :fixed_cohort_marginal
        @test res_ln_none.intensity.mean[2] > res_ln_cond.intensity.mean[1]

        # Validation: prior mismatch, negative/NaN outcomes, non-integer positive accepted for :lognormal
        @test_throws ArgumentError fit_bayesian_cluster_hurdle(
            df_cont, :Y, :A, [:W]; cluster = :cluster, prior = prior_cnt, family = :lognormal,
        )
        @test_throws ArgumentError fit_bayesian_cluster_hurdle(
            df_cont, :Y, :A, [:W]; cluster = :cluster, prior = prior_ln, family = :nb2,
        )
        @test_throws ArgumentError fit_bayesian_cluster_hurdle(
            df_cont, :Y, :A, [:W]; cluster = :cluster, prior = prior_ln, family = :poisson,
        )
        @test_throws ArgumentError fit_bayesian_cluster_hurdle(
            df_cont, :Y, :A, [:W]; cluster = :cluster, prior = prior_ln, family = :unknown,
        )
        df_neg = copy(df_cont)
        df_neg.Y[1] = -0.1
        @test_throws ArgumentError fit_bayesian_cluster_hurdle(
            df_neg, :Y, :A, [:W]; cluster = :cluster, prior = prior_ln, family = :lognormal,
        )

        # Rate recovery, presence invariance, and exact offset scaling on effort-adjusted log-normal hurdle
        β1_true = [0.4, 0.75, -0.35]
        β2_true = [1.4, 0.65, -0.3]
        df_off = simulate_lognormal_hurdle(
            StableRNG(7010), fill(14, 18);
            σ_b1 = 0.3, σ_b2 = 0.25, σ_ε = 0.6, β1 = β1_true, β2 = β2_true,
            with_effort = true, integer_counts = false,
        )
        fit_off_col = fit_bayesian_cluster_hurdle(
            df_off, :Y, :A, [:W]; cluster = :cluster, prior = prior_ln, family = :lognormal, offset = :log_effort,
        )
        fit_off_vec = fit_bayesian_cluster_hurdle(
            df_off, :Y, :A, [:W]; cluster = :cluster, prior = prior_ln, family = :lognormal, offset = df_off.log_effort,
        )
        fit_no_off = fit_bayesian_cluster_hurdle(
            df_off, :Y, :A, [:W]; cluster = :cluster, prior = prior_ln, family = :lognormal,
        )
        @test fit_off_col.converged && fit_off_vec.converged
        @test fit_off_col.offset === :log_effort
        @test fit_off_col.metadata.offset_column === :log_effort
        @test fit_off_col.presence_fit.posterior_mean == fit_no_off.presence_fit.posterior_mean
        @test fit_off_col.intensity_fit.posterior_mean ≈ fit_off_vec.intensity_fit.posterior_mean atol = 1e-12
        @test abs(fit_off_col.intensity_fit.posterior_mean[1] - β2_true[1]) < 0.25
        @test abs(fit_off_col.intensity_fit.posterior_mean[2] - β2_true[2]) < 0.2
        @test abs(fit_off_col.intensity_fit.posterior_mean[3] - β2_true[3]) < 0.2
        @test fit_no_off.intensity_fit.posterior_mean[1] - fit_off_col.intensity_fit.posterior_mean[1] > 0.7

        res_u = bayesian_policy_contrast(
            fit_off_col, df_off, policy; deltas = [0.6], n_draws = 800, rng = StableRNG(7011), offset = 0.0,
        )
        res_3x = bayesian_policy_contrast(
            fit_off_col, df_off, policy; deltas = [0.6], n_draws = 800, rng = StableRNG(7011), offset = log(3.0),
        )
        @test res_u.presence.mean ≈ res_3x.presence.mean atol = 1e-12
        @test res_u.presence.sd ≈ res_3x.presence.sd atol = 1e-12
        @test res_3x.intensity.mean ≈ 3.0 .* res_u.intensity.mean rtol = 1e-10
        @test res_3x.intensity.sd ≈ 3.0 .* res_u.intensity.sd rtol = 1e-10
        @test res_3x.overall.mean ≈ 3.0 .* res_u.overall.mean rtol = 1e-10
        @test res_3x.overall.sd ≈ 3.0 .* res_u.overall.sd rtol = 1e-10

        # PSIS refinement works on :lognormal with and without offset
        res_psis = bayesian_policy_contrast(
            fit_off_col, df_off, policy; deltas = [0.6], n_draws = 2500, rng = StableRNG(7012),
            correction = :psis, offset = 0.0,
        )
        @test res_psis.metadata.intervals_available == true
        @test res_psis.metadata.uncertainty === :psis_refined_moments
        @test res_psis.metadata.psis_diagnostics.khat < 0.7
        @test res_psis.metadata.psis_diagnostics.ess >= 400
        @test all(res_psis.overall.lower .< res_psis.overall.mean .< res_psis.overall.upper)

        # MAR missing outcomes with vector offset subsets properly
        df_mar = copy(df_off)
        df_mar.Y = Vector{Union{Missing, Float64}}(df_mar.Y)
        df_mar.Y[1] = missing
        df_mar.Y[15] = missing
        fit_mar_col = fit_bayesian_cluster_hurdle(
            df_mar, :Y, :A, [:W]; cluster = :cluster, prior = prior_ln, family = :lognormal,
            handle_missing = :mar, offset = :log_effort,
        )
        fit_mar_vec = fit_bayesian_cluster_hurdle(
            df_mar, :Y, :A, [:W]; cluster = :cluster, prior = prior_ln, family = :lognormal,
            handle_missing = :mar, offset = df_mar.log_effort,
        )
        @test fit_mar_col.intensity_fit.posterior_mean ≈ fit_mar_vec.intensity_fit.posterior_mean atol = 1e-12

        # Non-converged fit withholds intervals and covariance
        fit_nc = fit_bayesian_cluster_hurdle(
            df_off, :Y, :A, [:W]; cluster = :cluster, prior = prior_ln, family = :lognormal, maxiter = 1,
        )
        @test !fit_nc.converged
        res_nc = bayesian_policy_contrast(
            fit_nc, df_off, policy; deltas = [0.6], n_draws = 200, rng = StableRNG(7013),
        )
        @test res_nc.metadata.intervals_available == false
        @test res_nc.metadata.uncertainty === :unavailable
        @test all(isnan, res_nc.overall.lower) && all(isnan, res_nc.intensity.covariance)
    end

    @testset "6. Synthetic PPC & upper-tail calibration: :lognormal vs :nb2 on log-normal counts" begin
        prior_ln = default_lognormal_hurdle_prior(3)
        prior_nb2 = default_hurdle_prior(3)
        policy = smooth_bounded_logit_shift_policy(-3.5, 3.5)

        β1_true = [0.4, 0.75, -0.35]
        β2_true = [1.5, 0.7, -0.3]
        σ_b1_true = 0.35
        σ_b2_true = 0.35
        σ_ε_true = 1.55

        df_heavy = simulate_lognormal_hurdle(
            StableRNG(7201), fill(15, 24);
            σ_b1 = σ_b1_true, σ_b2 = σ_b2_true, σ_ε = σ_ε_true,
            β1 = β1_true, β2 = β2_true,
            with_effort = true, integer_counts = true,
        )
        fit_ln = fit_bayesian_cluster_hurdle(
            df_heavy, :Y, :A, [:W]; cluster = :cluster, prior = prior_ln, family = :lognormal, offset = :log_effort,
        )
        fit_nb2 = fit_bayesian_cluster_hurdle(
            df_heavy, :Y, :A, [:W]; cluster = :cluster, prior = prior_nb2, family = :nb2, offset = :log_effort,
        )
        @test fit_ln.converged && fit_nb2.converged

        # Contrast estimation succeeds with PSIS on heavy-tailed log-normal counts
        res_ln = bayesian_policy_contrast(
            fit_ln, df_heavy, policy; deltas = [0.5], n_draws = 2500, rng = StableRNG(7202),
            correction = :psis, offset = 0.0,
        )
        @test res_ln.metadata.intervals_available == true
        @test res_ln.metadata.uncertainty === :psis_refined_moments
        @test res_ln.overall.mean[1] > 0.0
        @test res_ln.presence.mean[1] > 0.0
        @test res_ln.intensity.mean[1] > 0.0

        # Ground-truth unit-effort policy contrast for δ = 0.5 under the log-normal DGP
        a_shift = apply_policy_values(df_heavy.A, 0.5, policy)
        n_mc_b = 4000
        rng_oracle = StableRNG(7203)
        b1_mc = σ_b1_true .* randn(rng_oracle, n_mc_b)
        p_obs_true = mean(1.0 / (1.0 + exp(-(β1_true[1] + β1_true[2] * df_heavy.A[i] + β1_true[3] * df_heavy.W[i] + b)))
            for i in 1:nrow(df_heavy), b in b1_mc)
        p_pol_true = mean(1.0 / (1.0 + exp(-(β1_true[1] + β1_true[2] * a_shift[i] + β1_true[3] * df_heavy.W[i] + b)))
            for i in 1:nrow(df_heavy), b in b1_mc)
        σ2_tot_true = σ_ε_true^2 + σ_b2_true^2
        m_obs_true = [exp(β2_true[1] + β2_true[2] * df_heavy.A[i] + β2_true[3] * df_heavy.W[i] + 0.5 * σ2_tot_true)
            for i in 1:nrow(df_heavy)]
        m_pol_true = [exp(β2_true[1] + β2_true[2] * a_shift[i] + β2_true[3] * df_heavy.W[i] + 0.5 * σ2_tot_true)
            for i in 1:nrow(df_heavy)]
        ov_obs_true = mean((1.0 / (1.0 + exp(-(β1_true[1] + β1_true[2] * df_heavy.A[i] + β1_true[3] * df_heavy.W[i] + b)))) * m_obs_true[i]
            for i in 1:nrow(df_heavy), b in b1_mc)
        ov_pol_true = mean((1.0 / (1.0 + exp(-(β1_true[1] + β1_true[2] * a_shift[i] + β1_true[3] * df_heavy.W[i] + b)))) * m_pol_true[i]
            for i in 1:nrow(df_heavy), b in b1_mc)
        @test res_ln.presence.lower[1] < (p_pol_true - p_obs_true) < res_ln.presence.upper[1]
        @test res_ln.intensity.lower[1] < (mean(m_pol_true) - mean(m_obs_true)) < res_ln.intensity.upper[1]
        @test res_ln.overall.lower[1] < (ov_pol_true - ov_obs_true) < res_ln.overall.upper[1]

        # Posterior predictive check on positive counts: upper-tail q99 calibration
        pos_idx = findall(>(0), df_heavy.Y)
        y_pos_obs = Float64.(df_heavy.Y[pos_idx])
        q99_obs = quantile(y_pos_obs, 0.99)
        X_pos = hcat(ones(length(pos_idx)), df_heavy.A[pos_idx], df_heavy.W[pos_idx])
        off_pos = df_heavy.log_effort[pos_idx]
        c_pos = df_heavy.cluster[pos_idx]
        u_clusters = unique(c_pos)

        S_ppc = 400
        rng_ppc = StableRNG(7204)

        inf_ln = fit_ln.intensity_fit
        Z_ln = randn(rng_ppc, 3, S_ppc)
        ldiv!(inf_ln.block_state.beta_precision_chol.U, Z_ln)
        betas_ln = Z_ln .+ inf_ln.posterior_mean
        ln_q99 = Vector{Float64}(undef, S_ppc)
        for s in 1:S_ppc
            s_ε = sqrt(rand(rng_ppc, InverseGamma(inf_ln.residual_shape, inf_ln.residual_scale)))
            s_b = sqrt(rand(rng_ppc, InverseGamma(inf_ln.cluster_shape, inf_ln.cluster_scale)))
            bc = Dict(c => s_b * randn(rng_ppc) for c in u_clusters)
            ys = [Float64(max(1, round(Int, exp(clamp(dot(X_pos[ii, :], betas_ln[:, s]) + bc[c_pos[ii]] + off_pos[ii] + s_ε * randn(rng_ppc), -15.0, 20.0)))))
                for ii in eachindex(pos_idx)]
            ln_q99[s] = quantile(ys, 0.99)
        end

        inf_nb2 = fit_nb2.intensity_fit
        Z_nb = randn(rng_ppc, 3, S_ppc)
        ldiv!(inf_nb2.block_state.beta_precision_chol.U, Z_nb)
        betas_nb = Z_nb .+ inf_nb2.posterior_mean
        nb_q99 = Vector{Float64}(undef, S_ppc)
        for s in 1:S_ppc
            θ = exp(inf_nb2.log_dispersion_mean + sqrt(inf_nb2.log_dispersion_var) * randn(rng_ppc))
            s_b = sqrt(rand(rng_ppc, InverseGamma(inf_nb2.cluster_shape, inf_nb2.cluster_scale)))
            bc = Dict(c => s_b * randn(rng_ppc) for c in u_clusters)
            ys = Vector{Float64}(undef, length(pos_idx))
            for ii in eachindex(pos_idx)
                μ = exp(clamp(dot(X_pos[ii, :], betas_nb[:, s]) + bc[c_pos[ii]] + off_pos[ii], -15.0, 20.0))
                p_nb = θ / (θ + μ)
                y = 0
                while y == 0
                    y = rand(rng_ppc, NegativeBinomial(θ, p_nb))
                end
                ys[ii] = Float64(y)
            end
            nb_q99[s] = quantile(ys, 0.99)
        end

        p_q99_ln = mean(ln_q99 .>= q99_obs)
        p_q99_nb = mean(nb_q99 .>= q99_obs)
        @test 0.15 <= p_q99_ln <= 0.85
        @test abs(median(ln_q99) - q99_obs) / q99_obs < abs(median(nb_q99) - q99_obs) / q99_obs
        @test p_q99_nb < p_q99_ln
    end
end
