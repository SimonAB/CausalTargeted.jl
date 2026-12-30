using Test
using CausalTargeted
using DataFrames
using LinearAlgebra
using StableRNGs

@testset "Issue #56: Pairwise bayesian_arm_contrasts & multiplicative/threshold policies" begin
    rng = StableRNG(5601)
    rows = NamedTuple[]
    for cl in 1:24
        arm = cl <= 8 ? "R" : (cl <= 16 ? "SS" : "SC")
        u_cl = 0.25 * randn(rng)
        for _ in 1:8
            w = randn(rng)
            score = 0.5 * w + randn(rng)
            p_pos = inv(1.0 + exp(-(0.4 + (arm == "SS" ? -0.4 : arm == "SC" ? -1.0 : 0.0) + 0.3 * w + u_cl)))
            y = rand(rng) < p_pos ? exp(1.6 + (arm == "SS" ? -0.25 : arm == "SC" ? -0.75 : 0.0) + 0.2 * w + 0.3 * randn(rng)) : 0.0
            push!(rows, (cluster = cl, arm = arm, W = w, burden_score = score, Y = y))
        end
    end
    df = DataFrame(rows)

    prior_h = ClusterHurdlePrior(
        presence = ClusterLogisticPrior(; mean = zeros(4), covariance = 4.0 * Matrix{Float64}(I, 4, 4), cluster_shape = 2.5, cluster_scale = 0.5),
        intensity = ClusterGaussianPrior(; mean = zeros(4), covariance = 4.0 * Matrix{Float64}(I, 4, 4), cluster_shape = 2.5, cluster_scale = 0.5, residual_shape = 2.5, residual_scale = 0.5),
    )
    fit_h = fit_bayesian_cluster_hurdle(df, :Y, :arm, [:W]; cluster = :cluster, prior = prior_h, family = :lognormal)

    @testset "Failed hurdle fits do not supply intervals" begin
        failed = fit_bayesian_cluster_hurdle(df, :Y, :arm, [:W]; cluster=:cluster,
            prior=prior_h, family=:lognormal, maxiter=1)
        @test !failed.converged
        @test_throws ArgumentError bayesian_arm_contrasts(failed, df; reference="R", arms=["SS"])
        @test_throws ArgumentError posterior_predictive(failed, df)
    end

    @testset "bayesian_arm_contrasts pairwise & custom contrasts" begin
        pw = bayesian_arm_contrasts(fit_h, df; reference = "R", arms = ["SS", "SC"], pairwise = true, n_draws = 400, rng = StableRNG(5602))
        @test length(pw.contrast_labels) == 3
        @test pw.contrast_labels == [:SS_vs_R, :SC_vs_R, :SC_vs_SS]
        @test size(pw.overall.covariance) == (3, 3)
        @test length(pw.overall.prob_lt) == 3
        @test all(0.0 .<= pw.overall.prob_lt .<= 1.0)
        @test all(isapprox.(pw.overall.prob_lt .+ pw.overall.prob_gt, 1.0; atol = 0.02))
        # Exact additivity on shared draws: (SC - R) - (SS - R) == (SC - SS)
        @test isapprox(pw.overall.mean[2] - pw.overall.mean[1], pw.overall.mean[3]; atol = 1e-10)
        @test pw.overall.prob_lt[2] > 0.8

        cust = bayesian_arm_contrasts(fit_h, df; reference = "R", contrasts = [("SC", "SS")], n_draws = 400, rng = StableRNG(5602))
        @test cust.contrast_labels == [:SC_vs_SS]
        @test size(cust.overall.covariance) == (1, 1)
        @test cust.contrast_pairs == [("SC", "SS")]
    end

    @testset "DynamicThresholdPolicy on BayesianClusterHurdleFit" begin
        pol_top = dynamic_threshold_policy(:burden_score; treated_value = "SC", control_value = "R")
        res_top = bayesian_policy_contrast(fit_h, df, pol_top; deltas = [0.25, 0.5, 0.75], n_draws = 300, rng = StableRNG(5603))
        @test length(res_top.mean) == 3
        @test all(isfinite, res_top.mean)
        @test res_top.metadata.functional === :policy_vs_observed
        # Treating a larger fraction with SC (lower burden) reduces expected outcome further
        @test res_top.mean[3] < res_top.mean[1]

        pol_thresh = dynamic_threshold_policy(:burden_score; treated_value = "SC", control_value = "R", threshold = 0.5)
        res_thresh = bayesian_policy_contrast(fit_h, df, pol_thresh; deltas = [0.0], n_draws = 300, rng = StableRNG(5604))
        @test length(res_thresh.mean) == 1 && isfinite(res_thresh.mean[1])
    end

    @testset "multiplicative_shift_policy on continuous Bayesian fits" begin
        rng_c = StableRNG(5605)
        n_c = 120
        W_c = randn(rng_c, n_c)
        A_c = exp.(0.2 .+ 0.3 .* W_c .+ 0.3 .* randn(rng_c, n_c))
        Y_c = 1.0 .+ 0.8 .* A_c .+ 0.4 .* W_c .+ 0.5 .* randn(rng_c, n_c)
        df_c = DataFrame(W = W_c, A = A_c, Y = Y_c)
        fit_g = fit_bayesian_gcomp(df_c, :Y, :A, [:W]; prior = ConjugateGaussianPrior(; mean = zeros(3), covariance = 4.0 * Matrix{Float64}(I, 3, 3), shape = 2.5, scale = 0.5))
        pol_mult = multiplicative_shift_policy(; lower_q = 0.01, upper_q = 0.99)
        res_mult = bayesian_policy_contrast(fit_g, df_c, pol_mult; deltas = [-0.2, 0.0, 0.2])
        @test res_mult.metadata.policy_constants.kind === :multiplicative_shift
        @test res_mult.mean[3] > res_mult.mean[1]
        @test isapprox(res_mult.mean[2], 0.0; atol = 0.05)

        # Clamped additive ShiftPolicy remains rejected
        @test_throws ArgumentError bayesian_policy_contrast(fit_g, df_c, additive_shift_policy(); deltas = [0.5])
    end
end
