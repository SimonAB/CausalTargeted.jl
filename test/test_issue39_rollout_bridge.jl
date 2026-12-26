using Test
using CausalDynamics
using CausalTargeted
using DataFrames
using LinearAlgebra
using StableRNGs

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
        @test roll_h isa CounterfactualTrajectoryRollout
        @test roll_h.summary.contrast_means[:SC_vs_R][1] == 0.0
        @test roll_h.summary.contrast_means[:SC_vs_R][end] < 0.0
    end
end
