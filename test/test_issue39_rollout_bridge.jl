using Test
using CausalDynamics
using CausalTargeted
using DataFrames
using LinearAlgebra
using StableRNGs
using Statistics

@testset "Issue #39: CausalTargeted trajectory rollout adapters" begin
    rng = StableRNG(3910)
    rows = NamedTuple[]
    for cl in 1:20
        u_cl = 0.25 * randn(rng)
        for _ in 1:8
            w = randn(rng)
            lag_y = 1.0 + 0.5 * randn(rng)
            arm = rand(rng) < 0.5 ? 0.0 : 1.0
            y = 0.5 + 0.6 * lag_y - 0.8 * arm + 0.3 * w + u_cl + 0.4 * randn(rng)
            push!(rows, (cluster = cl, W = w, lag_Y = lag_y, A = arm, Y = y))
        end
    end
    df = DataFrame(rows)

    @testset "BayesianClusterGCompFit rollout" begin
        prior_g = ClusterGaussianPrior(;
            mean = zeros(4), covariance = 4.0 * Matrix{Float64}(I, 4, 4),
            cluster_shape = 2.5, cluster_scale = 0.5,
            residual_shape = 2.5, residual_scale = 0.5,
        )
        fit_g = fit_bayesian_cluster_gcomp(df, :Y, :A, [:W, :lag_Y]; cluster = :cluster, prior = prior_g)
        roll_g = simulate_counterfactual_trajectories(
            fit_g, df[1:32, :], [:control => 0.0, :treated => 1.0];
            horizon = 3, state_col = :Y, lag_col = :lag_Y, n_draws = 150, rng = StableRNG(3911),
        )
        @test roll_g.metadata.shared_exogenous_draws
        @test roll_g.metadata.innovation_schedule === :unit_mechanism
        baseline = df[1:32, :]
        design = CausalTargeted._rollout_design(fit_g, baseline, :lag_Y, baseline.Y)
        for arm in (0.0, 1.0, 0.0)
            lag = randn(rng, nrow(baseline))
            expected = CausalTargeted._arm_design_matrix(fit_g, DataFrames.transform(baseline, :Y => (_ -> lag) => :lag_Y), arm)
            @test design(lag, arm) == expected
        end
        # At constant predictors, differencing cancels the persistent site intercept.
        repeated = simulate_counterfactual_trajectories(fit_g, df[1:1, :], (a = 0.0, b = 0.0);
            horizon = 2, n_draws = 4000, rng = StableRNG(3981))
        visits = repeated.trajectories[:a].rows[:, 2:3]
        @test visits == repeated.trajectories[:b].rows[:, 2:3]
        @test all(iszero, repeated.contrasts[:b_vs_a].rows)
        @test var(visits[:, 2] - visits[:, 1]) ≈ 2 * fit_g.residual_scale / (fit_g.residual_shape - 1) rtol=0.1
        failed = fit_bayesian_cluster_gcomp(df, :Y, :A, [:W, :lag_Y]; cluster = :cluster, prior = prior_g, maxiter = 1)
        @test_throws ArgumentError posterior_predictive(failed, baseline)
        @test_throws ArgumentError simulate_counterfactual_trajectories(failed, baseline, (a = 0.0,); horizon = 1)
        @test roll_g isa CounterfactualTrajectoryRollout
        @test roll_g.summary.contrast_means[:treated_vs_control][1] == 0.0
        @test roll_g.summary.contrast_means[:treated_vs_control][end] < -0.5
        @test roll_g.summary.contrast_prob_lt[:treated_vs_control][end] > 0.9
    end

    @testset "BayesianClusterHurdleFit rollout" begin
        rng_h = StableRNG(3912)
        rows_h = NamedTuple[]
        for cl in 1:24
            arm = cl <= 12 ? "R" : "SC"
            u_cl = 0.2 * randn(rng_h)
            for _ in 1:8
                w = randn(rng_h)
                lag_y = max(0.0, 1.0 + 0.5 * randn(rng_h))
                p_pos = inv(1.0 + exp(-(0.5 + (arm == "SC" ? -1.0 : 0.0) + 0.2 * lag_y + u_cl)))
                y = rand(rng_h) < p_pos ? exp(1.2 + (arm == "SC" ? -0.6 : 0.0) + 0.15 * lag_y + 0.3 * randn(rng_h)) : 0.0
                push!(rows_h, (cluster = cl, arm = arm, W = w, lag_Y = lag_y, Y = y))
            end
        end
        df_h = DataFrame(rows_h)
        prior_h = ClusterHurdlePrior(
            presence = ClusterLogisticPrior(; mean = zeros(4), covariance = 4.0 * Matrix{Float64}(I, 4, 4), cluster_shape = 2.5, cluster_scale = 0.5),
            intensity = ClusterGaussianPrior(; mean = zeros(4), covariance = 4.0 * Matrix{Float64}(I, 4, 4), cluster_shape = 2.5, cluster_scale = 0.5, residual_shape = 2.5, residual_scale = 0.5),
        )
        fit_h = fit_bayesian_cluster_hurdle(df_h, :Y, :arm, [:W, :lag_Y]; cluster = :cluster, prior = prior_h, family = :lognormal)
        roll_h = simulate_counterfactual_trajectories(
            fit_h, df_h[1:32, :], [:R => "R", :SC => "SC"];
            horizon = 3, state_col = :Y, lag_col = :lag_Y, n_draws = 120, rng = StableRNG(3913),
        )
        counts = copy(df_h)
        counts.Y = round.(Int, counts.Y)
        count_prior = ClusterHurdlePrior(presence = prior_h.presence,
            intensity = ClusterCountPrior(mean = zeros(4), covariance = 4.0 * Matrix{Float64}(I, 4, 4),
                cluster_shape = 2.5, cluster_scale = 0.5, log_dispersion_mean = 0.0, log_dispersion_sd = 1.5))
        for family in (:poisson, :nb2)
            fit = fit_bayesian_cluster_hurdle(counts, :Y, :arm, [:W, :lag_Y];
                cluster = :cluster, prior = count_prior, family)
            run = simulate_counterfactual_trajectories(fit, counts[1:1, :], (a = "R", b = "R");
                horizon = 2, n_draws = 200, lag_col = :lag_Y, rng = StableRNG(3914))
            draws = run.trajectories[:a].rows
            @test draws == run.trajectories[:b].rows
            @test all(x -> isinteger(x) && x >= 0, draws)
            @test any(>(1), draws[:, 2])
        end
        @test roll_h isa CounterfactualTrajectoryRollout
        @test roll_h.summary.contrast_means[:SC_vs_R][1] == 0.0
        @test roll_h.summary.contrast_means[:SC_vs_R][end] < 0.0
    end
end


@testset "Conditional positive count quantiles" begin
    for (family, θ, p0, p1) in ((:poisson, 1.0, exp(-2), 2exp(-2)),
                                 (:nb2, 1.0, 1/3, 2/9), (:nb2, 2.0, 1/4, 1/4))
        draws = [CausalTargeted._rollout_positive_count(family, 2.0, θ, (i - 0.5)/5000) for i in 1:5000]
        @test all(x -> isinteger(x) && x >= 1, draws)
        @test issorted(draws)
        @test mean(draws) ≈ 2 / (1 - p0) atol=0.005
        @test mean(draws .> 1) ≈ 1 - p1 / (1 - p0) atol=0.0002
    end
end
