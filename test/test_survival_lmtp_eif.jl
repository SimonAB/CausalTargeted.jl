using CausalTargeted
using DataFrames
using StableRNGs
using Statistics
using Test

const _CompetingRiskSurvivalPolicy = CausalTargeted.CompetingRiskSurvivalPolicy

@inline _expit_surv_test(x) = x >= 0 ? inv(1 + exp(-x)) : exp(x) / (1 + exp(x))

function _simulate_discrete_tv_censor_survival(
    n::Int;
    rng = StableRNG(2026),
    recode_dict = Dict("0" => "1"),
)
    W = randn(rng, n)
    pA1 = _expit_surv_test.(0.15 .+ 0.45 .* W)
    A1_num = Float64.(rand(rng, n) .< pA1)
    C1 = Float64.(rand(rng, n) .< _expit_surv_test.(-2.0 .+ 0.7 .* A1_num .+ 0.6 .* W))
    fail1 = rand(rng, n) .< _expit_surv_test.(-1.35 .- 0.85 .* A1_num .+ 0.35 .* W)
    S1 = Float64.(.!fail1)

    L2 = 0.45 .* A1_num .+ 0.35 .* W .+ 0.35 .* randn(rng, n)
    pA2 = _expit_surv_test.(-0.1 .+ 0.5 .* A1_num .+ 0.5 .* L2)
    A2_num = Float64.(rand(rng, n) .< pA2)
    C2_raw = rand(rng, n) .< _expit_surv_test.(-2.05 .+ 0.75 .* A2_num .+ 0.55 .* L2)
    C2 = Float64.((C1 .> 0.5) .| C2_raw)
    fail2 = rand(rng, n) .< _expit_surv_test.(-1.25 .- 0.90 .* A2_num .+ 0.30 .* L2 .+ 0.25 .* W)
    S2 = Float64.((S1 .> 0.5) .& .!fail2)

    df = DataFrame(
        W = W,
        A1 = string.(Int.(A1_num)),
        L2 = L2,
        A2 = string.(Int.(A2_num)),
        C1 = C1,
        C2 = C2,
        S1 = S1,
        S2 = S2,
    )
    return df
end

function _discrete_tv_survival_oracle(;
    n_mc::Int = 50_000,
    rng = StableRNG(9001),
    recode_map = a -> a == 0.0 ? 1.0 : a,
)
    W = randn(rng, n_mc)
    pA1 = _expit_surv_test.(0.15 .+ 0.45 .* W)
    A1_nat = Float64.(rand(rng, n_mc) .< pA1)
    A1_pol = recode_map.(A1_nat)
    fail1 = rand(rng, n_mc) .< _expit_surv_test.(-1.35 .- 0.85 .* A1_pol .+ 0.35 .* W)
    S1 = .!fail1

    L2 = 0.45 .* A1_pol .+ 0.35 .* W .+ 0.35 .* randn(rng, n_mc)
    pA2 = _expit_surv_test.(-0.1 .+ 0.5 .* A1_pol .+ 0.5 .* L2)
    A2_nat = Float64.(rand(rng, n_mc) .< pA2)
    A2_pol = recode_map.(A2_nat)
    fail2 = rand(rng, n_mc) .< _expit_surv_test.(-1.25 .- 0.90 .* A2_pol .+ 0.30 .* L2 .+ 0.25 .* W)
    S2 = S1 .& .!fail2
    return mean(Float64.(S2))
end

function _simulate_continuous_tv_censor_survival(
    n::Int;
    rng = StableRNG(2027),
)
    W = randn(rng, n)
    A1 = clamp.(0.35 .* W .+ 0.65 .* randn(rng, n), -3.0, 3.0)
    C1 = Float64.(rand(rng, n) .< _expit_surv_test.(-2.1 .+ 0.55 .* A1 .+ 0.45 .* W))
    fail1 = rand(rng, n) .< _expit_surv_test.(-1.4 .- 0.6 .* A1 .+ 0.3 .* W)
    S1 = Float64.(.!fail1)

    L2 = 0.35 .* A1 .+ 0.3 .* W .+ 0.35 .* randn(rng, n)
    A2 = clamp.(0.35 .* L2 .+ 0.25 .* W .+ 0.65 .* randn(rng, n), -3.0, 3.0)
    C2_raw = rand(rng, n) .< _expit_surv_test.(-2.15 .+ 0.55 .* A2 .+ 0.5 .* L2)
    C2 = Float64.((C1 .> 0.5) .| C2_raw)
    fail2 = rand(rng, n) .< _expit_surv_test.(-1.3 .- 0.65 .* A2 .+ 0.25 .* L2 .+ 0.2 .* W)
    S2 = Float64.((S1 .> 0.5) .& .!fail2)

    return DataFrame(W = W, A1 = A1, L2 = L2, A2 = A2, C1 = C1, C2 = C2, S1 = S1, S2 = S2)
end

function _continuous_tv_survival_oracle(
    policy;
    delta::Float64 = 0.4,
    n_mc::Int = 50_000,
    rng = StableRNG(9002),
)
    W = randn(rng, n_mc)
    A1_nat = clamp.(0.35 .* W .+ 0.65 .* randn(rng, n_mc), -3.0, 3.0)
    A1_pol = apply_policy_values(A1_nat, delta, policy)
    fail1 = rand(rng, n_mc) .< _expit_surv_test.(-1.4 .- 0.6 .* A1_pol .+ 0.3 .* W)
    S1 = .!fail1

    L2 = 0.35 .* A1_pol .+ 0.3 .* W .+ 0.35 .* randn(rng, n_mc)
    A2_nat = clamp.(0.35 .* L2 .+ 0.25 .* W .+ 0.65 .* randn(rng, n_mc), -3.0, 3.0)
    A2_pol = apply_policy_values(A2_nat, delta, policy)
    fail2 = rand(rng, n_mc) .< _expit_surv_test.(-1.3 .- 0.65 .* A2_pol .+ 0.25 .* L2 .+ 0.2 .* W)
    S2 = S1 .& .!fail2
    return mean(Float64.(S2))
end

function _simulate_competing_risks_tv(
    n::Int;
    rng = StableRNG(3030),
)
    W = randn(rng, n)
    pA1 = _expit_surv_test.(0.1 .+ 0.45 .* W)
    A1_num = Float64.(rand(rng, n) .< pA1)
    C1 = Float64.(rand(rng, n) .< _expit_surv_test.(-2.2 .+ 0.6 .* A1_num .+ 0.5 .* W))

    # Sub-hazards at t=1: primary J=1, competing J=2 (mutually exclusive via multinomial softmax)
    η1_1 = -1.6 .- 0.8 .* A1_num .+ 0.35 .* W
    η2_1 = -1.1 .+ 0.35 .* A1_num .- 0.30 .* W
    denom1 = 1.0 .+ exp.(η1_1) .+ exp.(η2_1)
    p1_1 = exp.(η1_1) ./ denom1
    p2_1 = exp.(η2_1) ./ denom1
    u1 = rand(rng, n)
    E1_inc = Float64.(u1 .< p1_1)
    D1_inc = Float64.((u1 .>= p1_1) .& (u1 .< p1_1 .+ p2_1))
    alive1 = (E1_inc .< 0.5) .& (D1_inc .< 0.5)

    L2 = 0.4 .* A1_num .+ 0.3 .* W .+ 0.35 .* randn(rng, n)
    pA2 = _expit_surv_test.(0.0 .+ 0.45 .* A1_num .+ 0.45 .* L2)
    A2_num = Float64.(rand(rng, n) .< pA2)
    C2_raw = rand(rng, n) .< _expit_surv_test.(-2.2 .+ 0.65 .* A2_num .+ 0.45 .* L2)
    C2 = Float64.((C1 .> 0.5) .| C2_raw)

    η1_2 = -1.5 .- 0.85 .* A2_num .+ 0.3 .* L2 .+ 0.25 .* W
    η2_2 = -1.05 .+ 0.3 .* A2_num .- 0.25 .* L2
    denom2 = 1.0 .+ exp.(η1_2) .+ exp.(η2_2)
    p1_2 = exp.(η1_2) ./ denom2
    p2_2 = exp.(η2_2) ./ denom2
    u2 = rand(rng, n)
    E2_inc = Float64.(alive1 .& (u2 .< p1_2))
    D2_inc = Float64.(alive1 .& (u2 .>= p1_2) .& (u2 .< p1_2 .+ p2_2))

    E1 = E1_inc
    E2 = Float64.((E1_inc .> 0.5) .| (E2_inc .> 0.5))
    D1 = D1_inc
    D2 = Float64.((D1_inc .> 0.5) .| (D2_inc .> 0.5))

    return DataFrame(
        W = W,
        A1 = string.(Int.(A1_num)),
        L2 = L2,
        A2 = string.(Int.(A2_num)),
        C1 = C1,
        C2 = C2,
        E1 = E1,
        E2 = E2,
        D1 = D1,
        D2 = D2,
        E1_inc = E1_inc,
        E2_inc = E2_inc,
        D1_inc = D1_inc,
        D2_inc = D2_inc,
    )
end

function _competing_risks_oracle(;
    n_mc::Int = 60_000,
    rng = StableRNG(9003),
    recode_map = a -> a == 0.0 ? 1.0 : a,
)
    W = randn(rng, n_mc)
    pA1 = _expit_surv_test.(0.1 .+ 0.45 .* W)
    A1_nat = Float64.(rand(rng, n_mc) .< pA1)
    A1_pol = recode_map.(A1_nat)

    η1_1 = -1.6 .- 0.8 .* A1_pol .+ 0.35 .* W
    η2_1 = -1.1 .+ 0.35 .* A1_pol .- 0.30 .* W
    denom1 = 1.0 .+ exp.(η1_1) .+ exp.(η2_1)
    p1_1 = exp.(η1_1) ./ denom1
    p2_1 = exp.(η2_1) ./ denom1
    u1 = rand(rng, n_mc)
    E1 = u1 .< p1_1
    D1 = (u1 .>= p1_1) .& (u1 .< p1_1 .+ p2_1)
    alive1 = .!E1 .& .!D1

    L2 = 0.4 .* A1_pol .+ 0.3 .* W .+ 0.35 .* randn(rng, n_mc)
    pA2 = _expit_surv_test.(0.0 .+ 0.45 .* A1_pol .+ 0.45 .* L2)
    A2_nat = Float64.(rand(rng, n_mc) .< pA2)
    A2_pol = recode_map.(A2_nat)

    η1_2 = -1.5 .- 0.85 .* A2_pol .+ 0.3 .* L2 .+ 0.25 .* W
    η2_2 = -1.05 .+ 0.3 .* A2_pol .- 0.25 .* L2
    denom2 = 1.0 .+ exp.(η1_2) .+ exp.(η2_2)
    p1_2 = exp.(η1_2) ./ denom2
    u2 = rand(rng, n_mc)
    E2 = E1 .| (alive1 .& (u2 .< p1_2))
    return mean(Float64.(E2))
end

@testset "Survival LMTP EIF, discrete recodes, censoring hazards & competing risks" begin
    @testset "DiscreteTreatmentPolicy + time-varying censoring EIF & 30-rep coverage" begin
        ψ_true = _discrete_tv_survival_oracle()
        pol_recode = discrete_recode_policy(Dict("0" => "1"); levels = ["0", "1"])
        pol_static = discrete_static_policy("1"; levels = ["0", "1"])

        df = _simulate_discrete_tv_censor_survival(600; rng = StableRNG(101))
        est = SurvivalPolicy(
            [:A1, :A2], [:S1, :S2], [:W];
            time_vary = [Symbol[], [:L2]],
            censor = [:C1, :C2],
            policies = pol_recode,
            horizon = 2,
        )
        res = run_survival_lmtp(
            df, est;
            folds = 2,
            learners = SMALL_N_SL_LEARNERS,
            weight_truncation = false,
            rng = StableRNG(102),
        )
        @test res.inference_status === :available
        @test isfinite(res.estimate)
        @test isfinite(res.se) && res.se > 0
        @test res.se ≈ std(res.ic; corrected = true) / sqrt(res.n) atol = 1e-12
        @test res.ci_lower < res.estimate < res.ci_upper
        @test abs(res.estimate - ψ_true) < 0.08
        @test res.density_ratio === :classification
        @test res.positivity.ok

        # Static policy & shift=DiscreteTreatmentPolicy equivalence & censoring alias
        est_static = SurvivalPolicy(
            [:A1, :A2], [:S1, :S2], [:W];
            time_vary = [Symbol[], [:L2]],
            censoring = [:C1, :C2],
            shift = pol_static,
            horizon = 2,
        )
        res_static = run_survival_lmtp(
            df, est_static;
            folds = 2,
            learners = SMALL_N_SL_LEARNERS,
            weight_truncation = false,
            rng = StableRNG(102),
        )
        @test res_static.inference_status === :available
        @test isfinite(res_static.se) && res_static.se > 0
        @test abs(res_static.estimate - ψ_true) < 0.08

        # Default weight_truncation = true preserves truncated contract
        res_trunc = run_survival_lmtp(
            df, est;
            folds = 2,
            learners = SMALL_N_SL_LEARNERS,
            rng = StableRNG(102),
        )
        @test res_trunc.inference_status === :truncated_weights
        @test isnan(res_trunc.se) && isnan(res_trunc.ci_lower) && isnan(res_trunc.ci_upper)
        @test all(isnan, res_trunc.ic)

        # Constant censoring matches absent censoring
        df_nocens = copy(df)
        df_nocens.C1 .= 0.0
        df_nocens.C2 .= 0.0
        res_absent = run_survival_lmtp(
            df_nocens, [:A1, :A2], [:S1, :S2];
            baseline = [:W], time_vary = [Symbol[], [:L2]],
            policies = pol_recode, folds = 2, learners = SMALL_N_SL_LEARNERS,
            weight_truncation = false, rng = StableRNG(103),
        )
        res_const = run_survival_lmtp(
            df_nocens, [:A1, :A2], [:S1, :S2];
            baseline = [:W], time_vary = [Symbol[], [:L2]],
            censor = [:C1, :C2], policies = pol_recode, folds = 2,
            learners = SMALL_N_SL_LEARNERS, weight_truncation = false,
            rng = StableRNG(103),
        )
        @test res_absent.estimate ≈ res_const.estimate atol = 1e-10
        @test res_absent.se ≈ res_const.se atol = 1e-10

        # 30-rep 95% CI coverage
        covered = 0
        reps = 30
        for r in 1:reps
            df_r = _simulate_discrete_tv_censor_survival(450; rng = StableRNG(500 + r))
            out_r = run_survival_lmtp(
                df_r, est;
                folds = 2,
                learners = SMALL_N_SL_LEARNERS,
                weight_truncation = false,
                rng = StableRNG(600 + r),
            )
            @test out_r.inference_status === :available
            @test isfinite(out_r.se) && out_r.se > 0
            covered += Int(out_r.ci_lower <= ψ_true <= out_r.ci_upper)
        end
        cov = covered / reps
        @test 0.85 <= cov <= 1.0
    end

    @testset "Continuous unclamped shift + time-varying censoring EIF & 30-rep coverage" begin
        pol_cont = feasible_additive_shift_policy(-4.0, 4.0; sd_scale = 1.0)
        delta = 0.4
        ψ_true = _continuous_tv_survival_oracle(pol_cont; delta = delta)

        df = _simulate_continuous_tv_censor_survival(600; rng = StableRNG(201))
        est = SurvivalPolicy(
            [:A1, :A2], [:S1, :S2], [:W];
            time_vary = [Symbol[], [:L2]],
            censor = [:C1, :C2],
            shift = pol_cont,
            horizon = 2,
        )
        res = run_survival_lmtp(
            df, est;
            delta = delta,
            folds = 2,
            learners = SMALL_N_SL_LEARNERS,
            weight_truncation = false,
            rng = StableRNG(202),
        )
        @test res.inference_status === :available
        @test isfinite(res.estimate)
        @test isfinite(res.se) && res.se > 0
        @test res.se ≈ std(res.ic; corrected = true) / sqrt(res.n) atol = 1e-12
        @test res.ci_lower < res.estimate < res.ci_upper
        @test abs(res.estimate - ψ_true) < 0.08

        # 30-rep 95% CI coverage
        covered = 0
        reps = 30
        for r in 1:reps
            df_r = _simulate_continuous_tv_censor_survival(450; rng = StableRNG(700 + r))
            out_r = run_survival_lmtp(
                df_r, est;
                delta = delta,
                folds = 2,
                learners = SMALL_N_SL_LEARNERS,
                weight_truncation = false,
                rng = StableRNG(800 + r),
            )
            @test out_r.inference_status === :available
            @test isfinite(out_r.se) && out_r.se > 0
            covered += Int(out_r.ci_lower <= ψ_true <= out_r.ci_upper)
        end
        cov = covered / reps
        @test 0.85 <= cov <= 1.0
    end

    @testset "CompetingRiskSurvivalPolicy cumulative incidence vs censoring competing events" begin
        # Strictly distinct competing_events vs censoring validation
        @test_throws ArgumentError _CompetingRiskSurvivalPolicy(
            [:A1, :A2], [:E1, :E2], [:D1, :D2], [:W];
            censoring = [:D1, :D2],
        )
        @test_throws ArgumentError _CompetingRiskSurvivalPolicy(
            [:A1, :A2], [:E1, :E2], [:D1, :D2], [:W];
            censor = [:E1, :E2],
        )

        ψ_cif_true = _competing_risks_oracle()
        pol_recode = discrete_recode_policy(Dict("0" => "1"); levels = ["0", "1"])

        df = _simulate_competing_risks_tv(700; rng = StableRNG(301))
        cr_est = _CompetingRiskSurvivalPolicy(
            [:A1, :A2], [:E1, :E2], [:D1, :D2], [:W];
            time_vary = [Symbol[], [:L2]],
            censoring = [:C1, :C2],
            policies = pol_recode,
            horizon = 2,
        )
        res_cr = run_survival_lmtp(
            df, cr_est;
            folds = 2,
            learners = SMALL_N_SL_LEARNERS,
            weight_truncation = false,
            rng = StableRNG(302),
        )
        @test res_cr.estimand === :competing_risk_survival
        @test res_cr.inference_status === :available
        @test isfinite(res_cr.estimate)
        @test isfinite(res_cr.se) && res_cr.se > 0
        @test res_cr.se ≈ std(res_cr.ic; corrected = true) / sqrt(res_cr.n) atol = 1e-12
        @test res_cr.ci_lower < res_cr.estimate < res_cr.ci_upper
        @test abs(res_cr.estimate - ψ_cif_true) < 0.06

        grid_cr = execute_estimand(
            cr_est, df; metadata = false, folds = 2, learners = SMALL_N_SL_LEARNERS,
            weight_truncation = false, rng = StableRNG(302),
        )
        @test only(grid_cr.estimand) == "competing_risk_survival"
        @test only(grid_cr.inference_status) === :available
        @test only(grid_cr.est) ≈ res_cr.estimate
        @test only(grid_cr.se) ≈ res_cr.se

        # Incident event indicator layout matches cumulative layout
        cr_inc = _CompetingRiskSurvivalPolicy(
            [:A1, :A2], [:E1_inc, :E2_inc], [:D1_inc, :D2_inc], [:W];
            time_vary = [Symbol[], [:L2]],
            censoring = [:C1, :C2],
            policies = pol_recode,
            horizon = 2,
        )
        res_inc = run_survival_lmtp(
            df, cr_inc;
            folds = 2,
            learners = SMALL_N_SL_LEARNERS,
            weight_truncation = false,
            rng = StableRNG(302),
        )
        @test res_inc.estimate ≈ res_cr.estimate atol = 1e-10
        @test res_inc.se ≈ res_cr.se atol = 1e-10

        # Treating competing events as censoring (eliminating competing events -> net risk 1 - S_net)
        # differs cleanly from cause-specific cumulative incidence!
        df_net = copy(df)
        df_net.S_net1 = Float64.(df.E1 .< 0.5)
        df_net.S_net2 = Float64.(df.E2 .< 0.5)
        df_net.C_comp1 = Float64.((df.C1 .> 0.5) .| (df.D1 .> 0.5))
        df_net.C_comp2 = Float64.((df.C2 .> 0.5) .| (df.D2 .> 0.5))
        res_net_surv = run_survival_lmtp(
            df_net, [:A1, :A2], [:S_net1, :S_net2];
            baseline = [:W],
            time_vary = [Symbol[], [:L2]],
            censor = [:C_comp1, :C_comp2],
            policies = pol_recode,
            folds = 2,
            learners = SMALL_N_SL_LEARNERS,
            weight_truncation = false,
            rng = StableRNG(302),
        )
        net_cif = 1.0 - res_net_surv.estimate
        # Net risk (with competing events censored) exceeds cause-specific cumulative incidence
        @test net_cif > res_cr.estimate + 0.02

        # 30-rep 95% CI coverage for CompetingRiskSurvivalPolicy
        covered = 0
        reps = 30
        for r in 1:reps
            df_r = _simulate_competing_risks_tv(450; rng = StableRNG(900 + r))
            out_r = run_survival_lmtp(
                df_r, cr_est;
                folds = 2,
                learners = SMALL_N_SL_LEARNERS,
                weight_truncation = false,
                rng = StableRNG(1000 + r),
            )
            @test out_r.inference_status === :available
            @test isfinite(out_r.se) && out_r.se > 0
            covered += Int(out_r.ci_lower <= ψ_cif_true <= out_r.ci_upper)
        end
        cov = covered / reps
        @test 0.85 <= cov <= 1.0
    end
end
