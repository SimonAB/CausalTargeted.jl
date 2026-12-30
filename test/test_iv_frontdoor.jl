using CausalDynamics
using CausalTargeted
using DataFrames
using Distributions: Chisq, quantile
using Graphs
using LinearAlgebra
using StableRNGs
using Statistics
using Test

@testset "IV and Frontdoor queries and estimators" begin
    @testset "Conditional IV validity and InstrumentalVariableQuery" begin
        # Preserve existing 4-argument unconditional IV behavior
        g_iv = DiGraph(4)
        add_edge!(g_iv, 1, 2)  # Z -> X
        add_edge!(g_iv, 2, 3)  # X -> Y
        add_edge!(g_iv, 4, 2)  # U -> X
        add_edge!(g_iv, 4, 3)  # U -> Y
        @test is_valid_instrument(g_iv, 1, 2, 3) == true
        @test find_instruments(g_iv, 2, 3) == [1]

        # Conditional IV: W -> Z, W -> Y, Z -> X -> Y, U -> X, U -> Y
        # Unconditionally invalid (open Z <- W -> Y), valid given W
        g_cond = CausalGraph(5)
        set_node_prop!(g_cond, 1, :name, :Z)
        set_node_prop!(g_cond, 2, :name, :X)
        set_node_prop!(g_cond, 3, :name, :Y)
        set_node_prop!(g_cond, 4, :name, :U)
        set_node_prop!(g_cond, 5, :name, :W)
        add_edge!(g_cond, 1, 2)  # Z -> X
        add_edge!(g_cond, 2, 3)  # X -> Y
        add_edge!(g_cond, 4, 2)  # U -> X
        add_edge!(g_cond, 4, 3)  # U -> Y
        add_edge!(g_cond, 5, 1)  # W -> Z
        add_edge!(g_cond, 5, 3)  # W -> Y

        @test !is_valid_instrument(g_cond, 1, 2, 3)
        @test is_valid_instrument(g_cond, 1, 2, 3; conditioning = Set([5]))
        @test isempty(find_instruments(g_cond, 2, 3))
        @test 1 in find_instruments(g_cond, 2, 3; conditioning = Set([5]))

        # Negative conditional IV cases:
        # (a) Z in conditioning set
        @test !is_valid_instrument(g_cond, 1, 2, 3; conditioning = Set([1, 5]))
        # (b) X in conditioning set
        @test !is_valid_instrument(g_cond, 1, 2, 3; conditioning = Set([2, 5]))
        # (c) Y in conditioning set
        @test !is_valid_instrument(g_cond, 1, 2, 3; conditioning = Set([3, 5]))
        # (d) Z == X or Z == Y
        @test !is_valid_instrument(g_cond, 2, 2, 3; conditioning = Set([5]))
        @test !is_valid_instrument(g_cond, 3, 2, 3; conditioning = Set([5]))
        # (e) Direct exclusion violation Z -> Y even given W
        g_excl = DiGraph(5)
        add_edge!(g_excl, 1, 2)
        add_edge!(g_excl, 2, 3)
        add_edge!(g_excl, 1, 3)  # Z -> Y
        add_edge!(g_excl, 5, 1)
        add_edge!(g_excl, 5, 3)
        @test !is_valid_instrument(g_excl, 1, 2, 3; conditioning = Set([5]))

        # (f) Post-treatment Z (X -> Z) or post-treatment W (X -> W) rejected
        g_post = DiGraph(4)
        add_edge!(g_post, 2, 1)  # X -> Z
        add_edge!(g_post, 2, 3)  # X -> Y
        add_edge!(g_post, 4, 2)
        add_edge!(g_post, 4, 3)
        @test !is_valid_instrument(g_post, 1, 2, 3; conditioning = Set([4]))

        # InstrumentalVariableQuery with CausalGraph symbolic names
        q_iv_uncond = CausalDynamics.InstrumentalVariableQuery(:X, :Y; instrument = :Z)
        res_uncond = identify(g_cond, q_iv_uncond)
        @test !res_uncond.identifiable
        @test res_uncond.strategy === :instrumental_variable
        @test res_uncond.identification_status === :not_identified_by_procedure

        q_iv_cond = CausalDynamics.InstrumentalVariableQuery(
            :X, :Y; instrument = :Z, conditioning = [:W],
        )
        res_cond = identify(g_cond, q_iv_cond)
        @test res_cond.identifiable
        @test res_cond.strategy === :instrumental_variable
        @test res_cond.identification_status === :identified
        @test res_cond.adjustment == [:W]

        # Discovery mode (instrument = nothing)
        q_iv_auto = CausalDynamics.InstrumentalVariableQuery(:X, :Y; conditioning = [:W])
        res_auto = identify(g_cond, q_iv_auto)
        @test res_auto.identifiable
        @test res_auto.strategy === :instrumental_variable
        @test res_auto.adjustment == [:W]

        # No instrument exists when Z -> Y directly
        res_no_iv = identify(
            g_excl,
            CausalDynamics.InstrumentalVariableQuery(2, 3; instrument = 1, conditioning = [5]),
        )
        @test !res_no_iv.identifiable
        @test res_no_iv.strategy === :instrumental_variable
    end

    @testset "FrontdoorQuery identification" begin
        # Canonical frontdoor: A -> M -> Y, U -> A, U -> Y
        g_fd = CausalGraph(4)
        set_node_prop!(g_fd, 1, :name, :U)
        set_node_prop!(g_fd, 2, :name, :A)
        set_node_prop!(g_fd, 3, :name, :M)
        set_node_prop!(g_fd, 4, :name, :Y)
        add_edge!(g_fd, 1, 2)  # U -> A
        add_edge!(g_fd, 1, 4)  # U -> Y
        add_edge!(g_fd, 2, 3)  # A -> M
        add_edge!(g_fd, 3, 4)  # M -> Y

        res_auto = identify(g_fd, CausalDynamics.FrontdoorQuery(:A, :Y))
        @test res_auto.identifiable
        @test res_auto.strategy === :frontdoor
        @test res_auto.identification_status === :identified
        @test res_auto.mediators == [:M]

        res_explicit = identify(g_fd, CausalDynamics.FrontdoorQuery(:A, :Y; mediators = [:M]))
        @test res_explicit.identifiable
        @test res_explicit.strategy === :frontdoor
        @test res_explicit.mediators == [:M]

        # Negative frontdoor: direct A -> Y edge violates exhaustiveness
        g_direct = CausalGraph(4)
        for (i, nm) in enumerate((:U, :A, :M, :Y))
            set_node_prop!(g_direct, i, :name, nm)
        end
        add_edge!(g_direct, 1, 2)
        add_edge!(g_direct, 1, 4)
        add_edge!(g_direct, 2, 3)
        add_edge!(g_direct, 3, 4)
        add_edge!(g_direct, 2, 4)  # A -> Y direct effect breaks frontdoor

        res_bad1 = identify(g_direct, CausalDynamics.FrontdoorQuery(:A, :Y))
        @test !res_bad1.identifiable
        @test res_bad1.strategy === :frontdoor
        @test res_bad1.identification_status === :not_identified_by_procedure

        res_bad2 = identify(g_direct, CausalDynamics.FrontdoorQuery(:A, :Y; mediators = :M))
        @test !res_bad2.identifiable

        # Negative frontdoor: U -> M confounds A -> M / M -> Y
        g_um = DiGraph(4)
        add_edge!(g_um, 1, 2)
        add_edge!(g_um, 1, 4)
        add_edge!(g_um, 1, 3)  # U -> M
        add_edge!(g_um, 2, 3)
        add_edge!(g_um, 3, 4)
        res_um = identify(g_um, CausalDynamics.FrontdoorQuery(2, 4; mediators = [3]))
        @test !res_um.identifiable
    end

    @testset "run_iv_estimator: recovery, weak-F warning, and certificate gate" begin
        rng = StableRNG(2026)
        n = 3000
        true_beta = 1.5
        W = randn(rng, n)
        U = randn(rng, n)
        Z = 0.6 .* W .+ randn(rng, n)
        A = 0.9 .* Z .+ 0.5 .* W .+ 1.8 .* U .+ 0.5 .* randn(rng, n)
        # Strong positive confounding via U (OLS is severely biased upward)
        Y = true_beta .* A .+ 0.4 .* W .+ 2.5 .* U .+ randn(rng, n)
        df = DataFrame(Y = Y, A = A, Z = Z, W = W)

        # OLS check: heavily biased above true_beta
        X_ols = hcat(ones(n), A, W)
        ols_beta = (X_ols \ Y)[2]
        @test ols_beta > true_beta + 0.5

        res_iv = run_iv_estimator(df, :Y, :A, :Z; covariates = [:W])
        @test res_iv.method === :iv_2sls
        @test abs(res_iv.estimate - true_beta) < 0.15
        @test res_iv.ci_lower < true_beta < res_iv.ci_upper
        @test res_iv.se > 0.0
        @test isapprox(res_iv.se, sqrt(sum(abs2, res_iv.ic) / n^2); rtol = 1e-10)
        @test isapprox(mean(res_iv.ic), 0.0; atol = 1e-10)
        @test res_iv.first_stage_f > 50.0
        @test !res_iv.weak_instrument_warning
        @test res_iv.wald_status === :available
        @test res_iv.confidence_set_method === :anderson_rubin_hc1
        @test res_iv.confidence_level == 0.95
        @test only(res_iv.confidence_set)[1] < true_beta < only(res_iv.confidence_set)[2]

        # Exact equivalence to FWL Wald ratio on residualized Z, A, Y
        W_mat = hcat(ones(n), W)
        proj_W(v) = v .- W_mat * (W_mat \ v)
        zt, at, yt = proj_W(Z), proj_W(A), proj_W(Y)
        @test isapprox(res_iv.estimate, dot(zt, yt) / dot(zt, at); atol = 1e-12)

        # Weak instrument warning (F < 10)
        rng_w = StableRNG(77)
        n_w = 300
        Z_weak = randn(rng_w, n_w)
        U_w = randn(rng_w, n_w)
        A_weak = 0.04 .* Z_weak .+ 1.2 .* U_w .+ randn(rng_w, n_w)
        Y_weak = true_beta .* A_weak .+ 1.5 .* U_w .+ randn(rng_w, n_w)
        df_weak = DataFrame(Y = Y_weak, A = A_weak, Z = Z_weak)
        res_weak = @test_logs (:warn, r"Weak instrument") run_iv_estimator(
            df_weak, :Y, :A, :Z,
        )
        @test res_weak.first_stage_f < 10.0
        @test res_weak.weak_instrument_warning
        @test res_weak.wald_status === :weak_instrument

        # Certificate gate acceptance and refusal
        g_cond = CausalGraph(5)
        for (i, nm) in enumerate((:Z, :X, :Y, :U, :W))
            set_node_prop!(g_cond, i, :name, nm)
        end
        add_edge!(g_cond, 1, 2)
        add_edge!(g_cond, 2, 3)
        add_edge!(g_cond, 4, 2)
        add_edge!(g_cond, 4, 3)
        add_edge!(g_cond, 5, 1)
        add_edge!(g_cond, 5, 3)

        id_good = identify(
            g_cond,
            CausalDynamics.InstrumentalVariableQuery(:X, :Y; instrument = :Z, conditioning = [:W]),
        )
        df_named = DataFrame(Y = Y, X = A, Z = Z, W = W)
        res_cert = run_iv_estimator(df_named, :Y, :X, :Z; covariates = [:W], identification = id_good)
        @test isapprox(res_cert.estimate, res_iv.estimate; atol = 1e-12)

        # Missing required conditioning covariate W refused
        @test_throws ArgumentError run_iv_estimator(
            df_named, :Y, :X, :Z; covariates = Symbol[], identification = id_good,
        )

        # Unidentified IV certificate refused
        id_bad = identify(
            g_cond,
            CausalDynamics.InstrumentalVariableQuery(:X, :Y; instrument = :Z),
        )
        @test !id_bad.identifiable
        @test_throws ArgumentError run_iv_estimator(
            df_named, :Y, :X, :Z; covariates = [:W], identification = id_bad,
        )

        # Wrong strategy (backdoor) refused
        id_wrong = identify(g_cond, TotalEffectQuery(:X, :Y))
        @test_throws ArgumentError run_iv_estimator(
            df_named, :Y, :X, :Z; covariates = [:W], identification = id_wrong,
        )
    end

    @testset "Anderson–Rubin test inversion" begin
        solve = CausalTargeted._iv_quadratic_set
        @test solve(1.0, 0.0, -1.0) == [(-1.0, 1.0)]
        @test solve(-1.0, 0.0, 1.0) == [(-Inf, -1.0), (1.0, Inf)]
        @test solve(1.0, -2.0, 1.0) == [(1.0, 1.0)]
        @test solve(-1.0, 2.0, -1.0) == [(-Inf, Inf)]
        @test solve(0.0, 2.0, -1.0) == [(-Inf, 0.5)]
        @test solve(0.0, -2.0, 1.0) == [(0.5, Inf)]
        @test isempty(solve(1.0, 0.0, 1.0))
        @test isempty(solve(0.0, 0.0, 1.0))
        @test solve(0.0, 0.0, 0.0) == [(-Inf, Inf)]
        # Tiny positive discriminants for a < 0 must never yield touching tails lo == hi.
        tiny_norm = solve(-Float64(2^52 - 1), Float64(2^53 - 1), -Float64(2^52))
        @test tiny_norm == [(-Inf, Inf)] || (length(tiny_norm) == 2 && tiny_norm[1][2] < tiny_norm[2][1])
        tiny_sub = solve(
            -ldexp(Float64(2^52 - 2), -52),
            ldexp(Float64(2^53 - 3), -537),
            -ldexp(Float64(2^52 - 1), -1022),
        )
        @test tiny_sub == [(-Inf, Inf)] || (length(tiny_sub) == 2 && tiny_sub[1][2] < tiny_sub[2][1])

        rng = StableRNG(835)
        n = 400
        W = randn(rng, n)
        Z = W .+ randn(rng, n)
        U = (1 .+ abs.(Z)) .* randn(rng, n)
        A = 0.6 .* Z .+ W .+ U
        Y = 2 .* A .+ W .+ U .+ (1 .+ Z .^ 2) .* randn(rng, n)
        Zmat = hcat(ones(n), W, Z)
        weight_z = vec(pinv(Zmat)[3, :])
        level = 0.90
        fit = run_iv_estimator(DataFrame(; Z, W, A, Y), :Y, :A, :Z; covariates = [:W], level)
        # Calculate the restricted regression anew at each candidate effect.
        function ar_statistic(β)
            restricted_y = Y .- β .* A
            coef = Zmat \ restricted_y
            residual = restricted_y .- Zmat * coef
            se2 = n / (n - size(Zmat, 2)) * sum(abs2, weight_z .* residual)
            return coef[3]^2 / se2
        end
        critical = quantile(Chisq(1), level)
        lower, upper = only(fit.confidence_set)
        @test ar_statistic(lower) ≈ critical
        @test ar_statistic(upper) ≈ critical
        @test ar_statistic((lower + upper) / 2) < critical
        @test ar_statistic(lower - 1) > critical
        @test ar_statistic(upper + 1) > critical

        # A zero sample first stage makes 2SLS undefined but leaves the test intact.
        Z = [-1.0, -1.0, 1.0, 1.0]
        A = [-1.0, 1.0, -1.0, 1.0]
        Y = Z .+ 0.5 .* A
        zero_stage = @test_logs (:warn, r"Weak instrument") run_iv_estimator(
            DataFrame(; Z, A, Y), :Y, :A, :Z,
        )
        @test zero_stage.wald_status === :unavailable
        @test ismissing(zero_stage.estimate)
        @test ismissing(zero_stage.ci_lower)
        @test length(zero_stage.confidence_set) == 2
        @test zero_stage.confidence_set[1][1] == -Inf
        @test zero_stage.confidence_set[2][2] == Inf
        @test zero_stage.confidence_set[1][2] < 0.5 < zero_stage.confidence_set[2][1]
    end

    @testset "run_frontdoor_estimator: recovery across binary/continuous & 30-rep coverage" begin
        # 1. Binary A, Binary M, Continuous Y with strong U confounding A <-> Y
        function sim_frontdoor_bin(rng, n)
            W = randn(rng, n)
            U = randn(rng, n)
            p_A = 1.0 ./ (1.0 .+ exp.(-(0.4 .* W .+ 1.6 .* U)))
            A = Float64.(rand(rng, n) .< p_A)
            p_M = 1.0 ./ (1.0 .+ exp.(-(-0.8 .+ 2.0 .* A .+ 0.4 .* W)))
            M = Float64.(rand(rng, n) .< p_M)
            Y = 2.0 .* M .+ 2.2 .* U .+ 0.5 .* W .+ 0.8 .* randn(rng, n)
            return DataFrame(Y = Y, A = A, M = M, W = W)
        end

        # True ATE = E[Y(1) - Y(0)] = 2.0 * E_W[p_M(1, W) - p_M(0, W)]
        rng_truth = StableRNG(999)
        W_mc = randn(rng_truth, 200_000)
        p1_mc = 1.0 ./ (1.0 .+ exp.(-(-0.8 .+ 2.0 .+ 0.4 .* W_mc)))
        p0_mc = 1.0 ./ (1.0 .+ exp.(-(-0.8 .+ 0.4 .* W_mc)))
        true_ate_bin = 2.0 * mean(p1_mc .- p0_mc)

        df_fd = sim_frontdoor_bin(StableRNG(101), 2000)
        # Naive OLS of Y ~ 1 + A + W is heavily confounded by U
        X_naive = hcat(ones(nrow(df_fd)), df_fd.A, df_fd.W)
        naive_est = (X_naive \ df_fd.Y)[2]
        @test naive_est > true_ate_bin + 0.6

        res_fd = run_frontdoor_estimator(df_fd, :Y, :A, :M; covariates = [:W])
        @test res_fd.method === :frontdoor
        @test res_fd.treatment_type === :binary
        @test res_fd.mediator_type === :binary
        @test abs(res_fd.estimate - true_ate_bin) < 0.18
        @test res_fd.se > 0.0
        @test res_fd.ci_lower < true_ate_bin < res_fd.ci_upper
        @test isapprox(mean(res_fd.ic), 0.0; atol = 1e-10)

        # 30-rep 95% CI coverage in [0.85, 1.0]
        n_reps = 30
        covered = 0
        for rep in 1:n_reps
            d_rep = sim_frontdoor_bin(StableRNG(5000 + rep), 800)
            r_rep = run_frontdoor_estimator(d_rep, :Y, :A, :M; covariates = [:W])
            if r_rep.ci_lower <= true_ate_bin <= r_rep.ci_upper
                covered += 1
            end
        end
        cov_rate = covered / n_reps
        @test 0.85 <= cov_rate <= 1.0

        # 2. Continuous A, Continuous M, Continuous Y with strong U confounding
        rng_c = StableRNG(2027)
        n_c = 2000
        W_c = randn(rng_c, n_c)
        U_c = randn(rng_c, n_c)
        A_c = 0.5 .* W_c .+ 1.2 .* U_c .+ randn(rng_c, n_c)
        M_c = 0.9 .* A_c .+ 0.3 .* W_c .+ randn(rng_c, n_c)
        Y_c = 1.6 .* M_c .+ 2.0 .* U_c .+ 0.4 .* W_c .+ 0.8 .* randn(rng_c, n_c)
        true_slope = 0.9 * 1.6  # 1.44
        df_c = DataFrame(Y = Y_c, A = A_c, M = M_c, W = W_c)

        naive_c = (hcat(ones(n_c), A_c, W_c) \ Y_c)[2]
        @test naive_c > true_slope + 0.4

        res_c = run_frontdoor_estimator(df_c, :Y, :A, :M; covariates = [:W])
        @test res_c.method === :frontdoor
        @test res_c.treatment_type === :continuous
        @test res_c.mediator_type === :continuous
        @test abs(res_c.estimate - true_slope) < 0.20
        @test res_c.gaussian_ratio_index > 1
        @test res_c.inference_status === :unstable_density_ratio
        @test isnan(res_c.se)
        linear = run_frontdoor_estimator(df_c, :Y, :A, :M; covariates = [:W], estimator = :linear_product)
        @test linear.ci_lower < true_slope < linear.ci_upper
        @test linear.se ≈ std(linear.ic) / sqrt(n_c)
        @test linear.estimate ≈ (hcat(ones(n_c), A_c, W_c) \ M_c)[2] *
            (hcat(ones(n_c), M_c, A_c, W_c) \ Y_c)[2]
        @test_throws ArgumentError run_frontdoor_estimator(df_fd, :Y, :A, :M; estimator = :linear_product)
        mild = DataFrame(A = A_c, M = M_c - 0.8A_c, Y = Y_c, W = W_c)
        regular = run_frontdoor_estimator(mild, :Y, :A, :M; covariates = [:W])
        @test regular.gaussian_ratio_index < 1
        @test regular.inference_status == :available && isfinite(regular.se)

        # 3. Binary A, Continuous M, Continuous Y
        rng_bm = StableRNG(303)
        n_bm = 1500
        W_bm = randn(rng_bm, n_bm)
        U_bm = randn(rng_bm, n_bm)
        A_bm = Float64.(rand(rng_bm, n_bm) .< (1.0 ./ (1.0 .+ exp.(-(0.3 .* W_bm .+ 1.2 .* U_bm)))))
        M_bm = 1.1 .* A_bm .+ 0.4 .* W_bm .+ randn(rng_bm, n_bm)
        Y_bm = 1.5 .* M_bm .+ 1.8 .* U_bm .+ 0.3 .* W_bm .+ 0.7 .* randn(rng_bm, n_bm)
        true_bm = 1.1 * 1.5  # 1.65
        df_bm = DataFrame(Y = Y_bm, A = A_bm, M = M_bm, W = W_bm)
        res_bm = run_frontdoor_estimator(df_bm, :Y, :A, :M; covariates = [:W])
        @test res_bm.treatment_type === :binary
        @test res_bm.mediator_type === :continuous
        @test abs(res_bm.estimate - true_bm) < 0.25
        @test res_bm.ci_lower < true_bm < res_bm.ci_upper

        # 4. Continuous A, Binary M, Continuous Y
        rng_cb = StableRNG(404)
        n_cb = 2000
        W_cb = randn(rng_cb, n_cb)
        U_cb = randn(rng_cb, n_cb)
        A_cb = 0.4 .* W_cb .+ 1.0 .* U_cb .+ randn(rng_cb, n_cb)
        pM_cb = 1.0 ./ (1.0 .+ exp.(-(-0.3 .+ 1.2 .* A_cb .+ 0.3 .* W_cb)))
        M_cb = Float64.(rand(rng_cb, n_cb) .< pM_cb)
        Y_cb = 2.0 .* M_cb .+ 1.5 .* U_cb .+ 0.4 .* W_cb .+ 0.7 .* randn(rng_cb, n_cb)
        # True average derivative = 2.0 * E[1.2 * pM(A,W) * (1 - pM(A,W))]
        true_cb = 2.0 * mean(1.2 .* pM_cb .* (1.0 .- pM_cb))
        df_cb = DataFrame(Y = Y_cb, A = A_cb, M = M_cb, W = W_cb)
        res_cb = run_frontdoor_estimator(df_cb, :Y, :A, :M; covariates = [:W])
        @test res_cb.treatment_type === :continuous
        @test res_cb.mediator_type === :binary
        @test abs(res_cb.estimate - true_cb) < 0.15
        @test res_cb.ci_lower < true_cb < res_cb.ci_upper

        # 5. Binary A, Continuous M, Binary Y (Gauss-Hermite path)
        rng_by = StableRNG(505)
        n_by = 2000
        W_by = randn(rng_by, n_by)
        U_by = randn(rng_by, n_by)
        A_by = Float64.(rand(rng_by, n_by) .< (1.0 ./ (1.0 .+ exp.(-(0.2 .* W_by .+ 1.0 .* U_by)))))
        M_by = 0.8 .* A_by .+ 0.3 .* W_by .+ randn(rng_by, n_by)
        Y_by = Float64.(rand(rng_by, n_by) .< (1.0 ./ (1.0 .+ exp.(-(-0.4 .+ 1.2 .* M_by .+ 1.4 .* U_by .+ 0.3 .* W_by)))))
        df_by = DataFrame(Y = Y_by, A = A_by, M = M_by, W = W_by)
        res_by = run_frontdoor_estimator(df_by, :Y, :A, :M; covariates = [:W])
        @test res_by.estimate > 0.05
        @test res_by.se > 0.0
        @test isfinite(res_by.ci_lower) && isfinite(res_by.ci_upper)

        # 4. Certificate gate acceptance & refusal
        g_fd = CausalGraph(4)
        for (i, nm) in enumerate((:U, :A, :M, :Y))
            set_node_prop!(g_fd, i, :name, nm)
        end
        add_edge!(g_fd, 1, 2)
        add_edge!(g_fd, 1, 4)
        add_edge!(g_fd, 2, 3)
        add_edge!(g_fd, 3, 4)
        id_fd = identify(g_fd, CausalDynamics.FrontdoorQuery(:A, :Y))
        res_fd_cert = run_frontdoor_estimator(
            df_fd, :Y, :A, :M; covariates = [:W], identification = id_fd,
        )
        @test isapprox(res_fd_cert.estimate, res_fd.estimate; atol = 1e-12)

        # Wrong mediator refused
        @test_throws ArgumentError run_frontdoor_estimator(
            df_fd, :Y, :A, :W; covariates = Symbol[], identification = id_fd,
        )

        # Unidentified frontdoor refused
        add_edge!(g_fd, 2, 4)
        id_fd_bad = identify(g_fd, CausalDynamics.FrontdoorQuery(:A, :Y))
        @test !id_fd_bad.identifiable
        @test_throws ArgumentError run_frontdoor_estimator(
            df_fd, :Y, :A, :M; covariates = [:W], identification = id_fd_bad,
        )
    end
end

@testset "Frontdoor score safeguards" begin
    rng = StableRNG(817)
    a = repeat([0.0, 1.0], 200)
    y = a + randn(rng, length(a))
    for exposure in (a, a + randn(rng, length(a)))
        # Near-deterministic mediator. Conditional residual SD hits the floor.
        m = 2exposure + 1e-9randn(rng, length(a))
        fit = run_frontdoor_estimator(DataFrame(; a = exposure, m, y), :y, :a, :m)
        @test fit.score_diagnostics.scale > 0
        @test fit.inference_status == :modified_score
        @test isfinite(fit.estimate)
        @test all(isnan, (fit.se, fit.ci_lower, fit.ci_upper))
    end
    fit = run_frontdoor_estimator(DataFrame(; a, m = copy(a), y), :y, :a, :m)
    @test fit.score_diagnostics.probability > 0
    @test isnan(fit.se)
end

@testset "Frontdoor degenerate scores and outcome unit rescaling" begin
    rng = StableRNG(90210)
    n = 400
    w = randn(rng, n)
    a_bin = Float64.(rand(rng, n) .< 0.5)
    a_cont = 0.3 .* w .+ randn(rng, n)
    m_bin = 0.5 .* a_bin .+ 0.3 .* w .+ randn(rng, n)
    m_cont = 0.25 .* a_cont .+ 0.3 .* w .+ randn(rng, n)

    for (a_vec, m_vec) in ((a_bin, m_bin), (a_cont, m_cont))
        for y_deg in (zeros(n), fill(5.0, n), 1.5 .+ 2.0 .* w)
            df_deg = DataFrame(; a = a_vec, m = m_vec, w, y = y_deg)
            for est in (:onestep, :linear_product)
                fit_deg = run_frontdoor_estimator(df_deg, :y, :a, :m; covariates = [:w], estimator = est)
                @test fit_deg.inference_status === :degenerate_score
                @test isfinite(fit_deg.estimate)
                @test all(isnan, (fit_deg.se, fit_deg.ci_lower, fit_deg.ci_upper))
                if est === :onestep
                    @test all(==(0), values(fit_deg.score_diagnostics))
                end
            end
        end
    end

    # Small estimable effect remains :available and scale-invariant across 1e-8..1e8.
    u = randn(rng, n)
    y_small_base = 0.05 .* m_cont .+ 0.5 .* u .+ 0.3 .* w .+ 0.4 .* randn(rng, n)
    for est in (:onestep, :linear_product)
        ref = run_frontdoor_estimator(
            DataFrame(; a = a_cont, m = m_cont, w, y = y_small_base),
            :y, :a, :m; covariates = [:w], estimator = est,
        )
        @test ref.inference_status === :available
        @test isfinite(ref.se) && ref.se > 0
        for y_scale in (1e-8, 1.0, 1e8)
            scaled = run_frontdoor_estimator(
                DataFrame(; a = a_cont, m = m_cont, w, y = y_scale .* y_small_base),
                :y, :a, :m; covariates = [:w], estimator = est,
            )
            @test scaled.inference_status === :available
            @test isapprox(scaled.estimate / y_scale, ref.estimate; rtol = 1e-12)
            @test isapprox(scaled.se / y_scale, ref.se; rtol = 1e-12)
            @test isapprox(scaled.ci_lower / y_scale, ref.ci_lower; rtol = 1e-12)
            @test isapprox(scaled.ci_upper / y_scale, ref.ci_upper; rtol = 1e-12)
        end

        # Large constant offset (|mean(y)| >> std(y)) stays :available.
        offset = run_frontdoor_estimator(
            DataFrame(; a = a_cont, m = m_cont, w, y = 1e13 .+ y_small_base),
            :y, :a, :m; covariates = [:w], estimator = est,
        )
        @test offset.inference_status === :available
        @test isfinite(offset.se) && offset.se > 0
        @test isfinite(offset.ci_lower) && isfinite(offset.ci_upper)
    end
end
