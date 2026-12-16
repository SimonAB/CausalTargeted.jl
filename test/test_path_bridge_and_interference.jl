using CausalDynamics
using CausalDynamics:
    PathGraph, PathEffectQuery, PathObligation, PathCertificate,
    derive_do_formula, certificate_status, is_certified
using CausalTargeted
using DataFrames
using Graphs
using StableRNGs
using Statistics
using Test

function _make_path_confounding_fixture()
    g = DiGraph(3)
    add_edge!(g, 1, 2)  # Z -> X
    add_edge!(g, 1, 3)  # Z -> Y
    add_edge!(g, 2, 3)  # X -> Y
    pg = PathGraph(g, (), [:Z, :X, :Y])
    q = PathEffectQuery(outcome = :Y, intervention = :X)
    deriv = derive_do_formula(pg, q)
    evidence = [
        PathObligation(
            o.key;
            state = :established,
            scope = o.scope,
            justification = "Stipulated causal SDE fixture",
            source = "Unit test",
        ) for o in deriv.certificate.obligations
    ]
    certified_deriv = derive_do_formula(pg, q; obligations = evidence)
    return pg, q, deriv, certified_deriv, evidence
end

function _simulate_partial_interference_dgp(
    rng;
    K::Int = 80,
    n_k::Int = 6,
    beta0::Float64 = 1.0,
    beta1::Float64 = 1.8,
    beta2::Float64 = 1.2,
    beta3::Float64 = 0.9,
    gamma0::Float64 = 0.0,
    gamma1::Float64 = 0.6,
    sigma_y::Float64 = 0.7,
)
    n = K * n_k
    cluster = Vector{Int}(undef, n)
    X = Vector{Float64}(undef, n)
    A = Vector{Int}(undef, n)
    Y = Vector{Float64}(undef, n)

    idx = 0
    for k in 1:K
        xk = randn(rng, n_k)
        ak = Vector{Int}(undef, n_k)
        for i in 1:n_k
            p = 1.0 / (1.0 + exp(-(gamma0 + gamma1 * xk[i])))
            ak[i] = rand(rng) < p ? 1 : 0
        end
        sum_a = sum(ak)
        for i in 1:n_k
            idx += 1
            a_bar_other = (sum_a - ak[i]) / (n_k - 1)
            cluster[idx] = k
            X[idx] = xk[i]
            A[idx] = ak[i]
            Y[idx] = beta0 + beta1 * ak[i] + beta2 * a_bar_other + beta3 * xk[i] +
                     sigma_y * randn(rng)
        end
    end
    return DataFrame(cluster = cluster, X = X, A = A, Y = Y)
end

@testset "PathCertificate bridge and partial interference" begin
    @testset "PathCertificate -> CausalTargeted bridge gates and execution" begin
        _, _, cond_deriv, cert_deriv, evidence = _make_path_confounding_fixture()
        @test certificate_status(cond_deriv.certificate) === :conditional
        @test certificate_status(cert_deriv.certificate) === :certified

        sched = [0.0, 0.5, 1.0, 1.5]
        rng = StableRNG(2026)
        n = 300
        z = randn(rng, n)
        p_x = 1.0 ./ (1.0 .+ exp.(-0.5 .* z))
        x_bin = Int.(rand(rng, n) .< p_x)
        y_bin_trt = 1.0 .+ 1.4 .* x_bin .+ 0.8 .* z .+ 0.4 .* randn(rng, n)
        df_disc = DataFrame(Z = z, X = x_bin, Y = y_bin_trt)

        # 1. Invalid obs_schedule rejected
        @test_throws ArgumentError CausalTargeted.plan_path_estimation(
            cert_deriv.certificate, Float64[],
        )
        @test_throws ArgumentError CausalTargeted.plan_path_estimation(
            cert_deriv.certificate, [1.0, 0.5],
        )
        @test_throws ArgumentError CausalTargeted.plan_path_estimation(
            cert_deriv.certificate, [0.0, NaN],
        )

        # 2. Certified proof blocked when recoverability_assumed = false
        plan_no_rec = CausalTargeted.plan_path_estimation(
            cert_deriv.certificate, sched; covariates = [:Z],
        )
        @test plan_no_rec isa CausalTargeted.PathEstimationPlan
        @test plan_no_rec.status === :blocked
        @test !plan_no_rec.recoverability_assumed
        @test occursin("recoverability_assumed=true", plan_no_rec.reason)
        @test plan_no_rec.treatment === :X
        @test plan_no_rec.outcome === :Y
        @test_throws ArgumentError CausalTargeted.execute_path_plan(
            plan_no_rec, df_disc; arm_hi = 1, arm_ref = 0, levels = [0, 1],
        )

        # 3. Conditional proof blocked when allow_conditional = false (even with recoverability)
        plan_cond_blocked = CausalTargeted.plan_path_estimation(
            cond_deriv.certificate, sched;
            recoverability_assumed = true, allow_conditional = false, covariates = [:Z],
        )
        @test plan_cond_blocked.status === :blocked
        @test occursin("allow_conditional=true", plan_cond_blocked.reason)
        @test_throws ArgumentError CausalTargeted.execute_path_plan(
            plan_cond_blocked, df_disc; arm_hi = 1, arm_ref = 0, levels = [0, 1],
        )

        # 4. Contradicted proof ALWAYS blocked even if allow_conditional=true & recoverability_assumed=true
        bad_ob = PathObligation(
            first(evidence).key;
            state = :contradicted,
            scope = first(evidence).scope,
            justification = "Violated noise condition",
            source = "Unit test",
        )
        contra_cert = PathCertificate(
            :derivation;
            context = cert_deriv.certificate.context,
            obligations = (bad_ob, evidence[2:end]...),
            checked = true,
        )
        plan_contra = CausalTargeted.plan_path_estimation(
            contra_cert, sched;
            recoverability_assumed = true, allow_conditional = true, covariates = [:Z],
        )
        @test plan_contra.status === :blocked
        @test occursin("contradicted", plan_contra.reason)
        @test_throws ArgumentError CausalTargeted.execute_path_plan(
            plan_contra, df_disc; arm_hi = 1, arm_ref = 0, levels = [0, 1],
        )

        # 5. Unverified proof ALWAYS blocked
        unver_cert = PathCertificate(
            :derivation;
            context = cert_deriv.certificate.context,
            obligations = cert_deriv.certificate.obligations,
            checked = false,
        )
        plan_unver = CausalTargeted.plan_path_estimation(
            unver_cert, sched;
            recoverability_assumed = true, allow_conditional = true, covariates = [:Z],
        )
        @test plan_unver.status === :blocked
        @test occursin("unverified", plan_unver.reason)
        @test_throws ArgumentError CausalTargeted.execute_path_plan(
            plan_unver, df_disc; arm_hi = 1, arm_ref = 0, levels = [0, 1],
        )

        # 6. Conditional proof allowed explicitly + recoverability_assumed = true -> :ready
        plan_cond_ok = CausalTargeted.plan_path_estimation(
            cond_deriv, sched;
            recoverability_assumed = true, allow_conditional = true, covariates = [:Z],
        )
        @test plan_cond_ok.status === :ready
        res_cond = CausalTargeted.execute_path_plan(
            plan_cond_ok, df_disc;
            method = :discrete_lmtp, arm_hi = 1, arm_ref = 0, levels = [0, 1],
            folds = 2, rng = StableRNG(11),
        )
        @test res_cond.path_plan_status === :ready
        @test res_cond.cert_status === :conditional
        @test abs(res_cond.estimate - 1.4) < 0.25

        # 7. Certified proof + recoverability_assumed = true -> :ready and accurate discrete + continuous LMTP
        plan_ready = CausalTargeted.plan_path_estimation(
            cert_deriv.certificate, sched;
            recoverability_assumed = true, covariates = [:Z],
        )
        @test plan_ready.status === :ready
        @test isempty(plan_ready.reason)

        res_disc = CausalTargeted.execute_path_plan(
            plan_ready, df_disc;
            method = :discrete_lmtp,
            policy = discrete_static_policy(1; levels = [0, 1]),
            folds = 2, rng = StableRNG(12),
        )
        @test res_disc.path_plan_status === :ready
        @test res_disc.cert_status === :certified
        @test isfinite(res_disc.estimate)

        # Continuous treatment via :lmtp_grid
        x_cont = 0.6 .* z .+ 0.7 .* randn(rng, n)
        y_cont = 0.5 .+ 1.3 .* x_cont .+ 0.7 .* z .+ 0.3 .* randn(rng, n)
        df_cont = DataFrame(Z = z, X = x_cont, Y = y_cont)
        grid_res = CausalTargeted.execute_path_plan(
            plan_ready, df_cont;
            method = :lmtp_grid,
            deltas = [-0.2, 0.0, 0.2],
            policy = feasible_additive_shift_policy(-2.5, 2.5; sd_scale = 1.0),
            folds = 2, parallel = false, simultaneous = false,
            weight_truncation = false, rng = StableRNG(13),
        )
        @test grid_res isa DataFrame
        @test nrow(grid_res) == 3
    end

    @testset "Partial interference IPW recovery and 30-rep coverage" begin
        beta0 = 1.0
        beta1 = 1.8
        beta2 = 1.2
        alpha0, alpha1 = 0.3, 0.7
        true_de1 = beta1
        true_de0 = beta1
        true_ie = beta2 * (alpha1 - alpha0)
        true_te = beta1 + beta2 * (alpha1 - alpha0)
        true_oe = (beta1 + beta2) * (alpha1 - alpha0)

        # Large-sample recovery check
        df_big = _simulate_partial_interference_dgp(
            StableRNG(101); K = 240, n_k = 6, beta0, beta1, beta2,
        )
        res = CausalTargeted.run_partial_interference(
            df_big, :Y, :A, [:X];
            cluster = :cluster, allocation_probs = (alpha0, alpha1),
        )
        @test res.method === :partial_interference_ipw
        @test res.K == 240
        @test res.allocation_probs == (alpha0, alpha1)
        @test length(res.cluster_ic.direct_alpha1) == 240
        @test isapprox(res.total.estimate, res.direct_alpha1.estimate + res.indirect.estimate; atol = 1e-12)
        @test res.spillover.estimate == res.indirect.estimate

        @test abs(res.direct_alpha1.estimate - true_de1) < 0.25
        @test abs(res.direct_alpha0.estimate - true_de0) < 0.25
        @test abs(res.indirect.estimate - true_ie) < 0.25
        @test abs(res.total.estimate - true_te) < 0.25
        @test abs(res.overall.estimate - true_oe) < 0.25

        # Empty covariates (unconfounded DGP)
        df_unconf = _simulate_partial_interference_dgp(
            StableRNG(102); K = 160, n_k = 6, beta0, beta1, beta2, gamma1 = 0.0, beta3 = 0.0,
        )
        res_unconf = CausalTargeted.run_partial_interference(
            df_unconf, :Y, :A;
            cluster = :cluster, allocation_probs = (alpha0, alpha1),
        )
        @test abs(res_unconf.direct_alpha1.estimate - true_de1) < 0.25
        @test abs(res_unconf.indirect.estimate - true_ie) < 0.25

        # Extreme joint weights over- and underflow before normalisation.
        # The two large homogeneous clusters never contribute to the opposite arm.
        a_extreme = vcat(zeros(Int, 1_100), ones(Int, 1_100), [0, 1])
        df_extreme = DataFrame(
            A = a_extreme, Y = 1 .+ 2 .* a_extreme,
            cluster = vcat(fill(1, 1_100), fill(2, 1_100), [3, 3]),
        )
        res_extreme = CausalTargeted.run_partial_interference(
            df_extreme, :Y, :A; cluster = :cluster, allocation_probs = (0.01, 0.99),
        )
        @test res_extreme.direct_alpha0.estimate ≈ 2.0
        @test res_extreme.direct_alpha1.estimate ≈ 2.0
        @test isfinite(res_extreme.overall.se)

        # Input validation checks
        @test_throws ArgumentError CausalTargeted.run_partial_interference(
            df_unconf, :Y, :A; cluster = :cluster, allocation_probs = (0.0, 0.7),
        )
        @test_throws ArgumentError CausalTargeted.run_partial_interference(
            df_unconf, :Y, :A; cluster = :cluster, clip = 0.6,
        )
        @test_throws ArgumentError CausalTargeted.run_partial_interference(
            df_unconf[df_unconf.cluster .== 1, :], :Y, :A; cluster = :cluster,
        )

        # 30-rep Monte Carlo 95% CI coverage in [0.85, 1.0]
        n_reps = 30
        cov_de1 = 0
        cov_ie = 0
        cov_te = 0
        cov_oe = 0
        for rep in 1:n_reps
            df_rep = _simulate_partial_interference_dgp(
                StableRNG(5000 + rep); K = 120, n_k = 5, gamma1 = 0.5, beta0, beta1, beta2,
            )
            r = CausalTargeted.run_partial_interference(
                df_rep, :Y, :A, [:X];
                cluster = :cluster, allocation_probs = (alpha0, alpha1), level = 0.95,
            )
            cov_de1 += Int(r.direct_alpha1.ci_lower <= true_de1 <= r.direct_alpha1.ci_upper)
            cov_ie += Int(r.indirect.ci_lower <= true_ie <= r.indirect.ci_upper)
            cov_te += Int(r.total.ci_lower <= true_te <= r.total.ci_upper)
            cov_oe += Int(r.overall.ci_lower <= true_oe <= r.overall.ci_upper)
        end
        @test 0.85 <= cov_de1 / n_reps <= 1.0
        @test 0.85 <= cov_ie / n_reps <= 1.0
        @test 0.85 <= cov_te / n_reps <= 1.0
        @test 0.85 <= cov_oe / n_reps <= 1.0
    end
end
