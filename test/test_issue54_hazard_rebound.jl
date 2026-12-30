using Test
using CausalTargeted
using DataFrames
using StableRNGs, LinearAlgebra, Statistics

@testset "Issue #54: Bayesian cluster discrete-time hazard & saturating rebound" begin
    @testset "fit_bayesian_cluster_hazard on irregular elapsed_days panel" begin
        rng = StableRNG(5401)
        rows = NamedTuple[]
        for cl in 1:30
            arm = cl <= 15 ? "control" : "treated"
            b_cl = 0.35 * randn(rng)
            for _ in 1:12
                w = randn(rng)
                dt = 5.0 + 25.0 * rand(rng)  # irregular 5–30 day intervals
                η = -3.8 + (arm == "treated" ? -0.9 : 0.0) + 0.3 * w + b_cl + log(dt)
                p = 1.0 - exp(-exp(η))
                ev = Int(rand(rng) < p)
                push!(rows, (cluster = cl, arm = arm, W = w, elapsed_days = dt, event = ev))
            end
        end
        df = DataFrame(rows)
        fit_hz = fit_bayesian_cluster_hazard(
            df, :event, :arm, [:W];
            cluster = :cluster, elapsed_col = :elapsed_days, link = :cloglog,
        )
        @test fit_hz isa BayesianClusterHazardFit
        @test fit_hz.status === :converged
        @test fit_hz.beta_mean[2] < -0.2  # treated reduces hazard
        @test fit_hz.sigma_b_mode > 0.0

        surv = bayesian_hazard_survival_contrast(
            fit_hz, df[1:40, :], [0.0, 14.0, 30.0, 60.0];
            reference = "control", arms = ["treated"], n_draws = 300, rng = StableRNG(5402),
        )
        @test surv.survival[:control].mean[1] == 1.0
        @test surv.survival[:treated].mean[end] > surv.survival[:control].mean[end]
        @test surv.contrasts[:treated_vs_control].prob_gt[end] > 0.9
    end

    @testset "fit_bayesian_saturating_rebound on irregular time panel" begin
        rng = StableRNG(5403)
        rows = NamedTuple[]
        for cl in 1:24
            arm = cl <= 12 ? "R" : "SC"
            b_cl = 0.25 * randn(rng)
            K_true = arm == "R" ? 4.0 : 2.5
            k_true = arm == "R" ? 0.08 : 0.04
            for _ in 1:10
                t_day = 2.0 + 58.0 * rand(rng)
                y = K_true * (1.0 - exp(-k_true * t_day)) + b_cl + 0.35 * randn(rng)
                push!(rows, (cluster = cl, arm = arm, elapsed_days = t_day, Y = y))
            end
        end
        df_r = DataFrame(rows)
        fit_r = fit_bayesian_saturating_rebound(df_r, :Y, :arm, :elapsed_days; cluster = :cluster)
        @test fit_r isa BayesianSaturatingReboundFit
        @test fit_r.status === :converged
        failed = fit_bayesian_saturating_rebound(df_r, :Y, :arm, :elapsed_days; cluster=:cluster, maxiter=1)
        @test failed.status === :not_converged
        @test_throws ArgumentError bayesian_rebound_contrasts(failed, [15]; reference="R")
        @test_throws ArgumentError bayesian_rebound_contrasts(fit_r, [15]; reference="R", arms=["typo"])
        # Recover asymptotes and slower rebound in SC
        idx_R = findfirst(==("R"), fit_r.arms)
        idx_SC = findfirst(==("SC"), fit_r.arms)
        @test abs(fit_r.K_mode[idx_R] - 4.0) < 0.7
        @test abs(fit_r.K_mode[idx_SC] - 2.5) < 0.7
        @test fit_r.half_time_mode[idx_SC] > fit_r.half_time_mode[idx_R]

        rc = bayesian_rebound_contrasts(fit_r, [0.0, 15.0, 30.0, 60.0]; reference = "R", n_draws = 300, rng = StableRNG(5404))
        @test rc.contrasts[:SC_vs_R].mean[end] < -0.5
        @test rc.contrasts[:SC_vs_R].prob_lt[end] > 0.9
        @test rc.half_time_contrasts[:SC_vs_R].prob_gt > 0.8
    end
end

@testset "Survival integrates the fitted interval law" begin
    df = DataFrame(arm=repeat(["a","b"], inner=80), cl=repeat(1:20, inner=8),
        ev=repeat([0,1], 80), dt=ones(160))
    target = df[1:1, :]
    for link in (:logit, :cloglog)
        f = fit_bayesian_cluster_hazard(df, :ev, :arm; cluster=:cl, link)
        @test f.status === :converged && f.metadata.hessian_min > 0
        @test isfinite(f.metadata.hessian_condition) && f.metadata.grad_norm <= 1e-5
        f31 = fit_bayesian_cluster_hazard(df, :ev, :arm; cluster=:cl, link, quadrature_order=31)
        @test f31.metadata.quadrature_order == 31 && f31.status === :converged
        @test f31.beta_mean ≈ f.beta_mean atol=1e-4
        draws = 2000
        result = bayesian_hazard_survival_contrast(f, target, [0, 1, 2]; reference="a",
            marginalize_random_effects=false, n_draws=draws, rng=StableRNG(1))
        η = (f.posterior_mean .+ cholesky(Symmetric(f.posterior_covariance)).L *
            randn(StableRNG(1), 3, draws))[1,:]
        survival = link === :logit ? inv.(1 .+ exp.(η)) : exp.(-exp.(η))
        @test result.survival[:a].mean ≈ [1.0, mean(survival), mean(abs2, survival)]
        @test_throws ArgumentError bayesian_hazard_survival_contrast(f, target, [1]; reference="a", arms=["typo"])
        @test_throws ArgumentError bayesian_hazard_survival_contrast(f, target, [1]; reference="typo")
        failed = fit_bayesian_cluster_hazard(df, :ev, :arm; cluster=:cl, link, maxiter=1)
        @test failed.status === :not_converged
        @test_throws ArgumentError bayesian_hazard_survival_contrast(failed, target, [1]; reference="a")
        if link === :logit
            @test_throws ArgumentError bayesian_hazard_survival_contrast(f, target, [1.5]; reference="a")
            @test_throws ArgumentError fit_bayesian_cluster_hazard(df, :ev, :arm; cluster=:cl, link, elapsed_col=:dt)
        end
    end
end
