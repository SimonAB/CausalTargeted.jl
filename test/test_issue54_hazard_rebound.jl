using Test
using CausalTargeted
using DataFrames
using StableRNGs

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
