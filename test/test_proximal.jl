using Test
using CausalTargeted
using CausalDynamics: identify, ProximalQuery, CausalGraph, set_node_prop!, proximal_condition_status, @scm
using DataFrames
using Graphs
using LinearAlgebra
using StableRNGs
using Statistics

function _build_valid_proximal_dag()
    # Node order: 1=U, 2=X, 3=Z (NCE), 4=A (treatment), 5=W (NCO), 6=Y (outcome)
    names = [:U, :X, :Z, :A, :W, :Y]
    g = DiGraph(6)
    for v in (3, 4, 5, 6)
        add_edge!(g, 1, v)  # U -> {Z, A, W, Y}
        add_edge!(g, 2, v)  # X -> {Z, A, W, Y}
    end
    add_edge!(g, 3, 4)      # Z -> A
    add_edge!(g, 4, 6)      # A -> Y
    return g, names
end

function _simulate_proximal_dgp(
    rng;
    n::Int = 800,
    true_ate::Float64 = 1.5,
    confounding_u_a::Float64 = 1.6,
    confounding_u_y::Float64 = 2.0,
    gamma_u_z::Float64 = 1.2,
    gamma_u_w::Float64 = 1.3,
    sigma_w::Float64 = 0.7,
    sigma_z::Float64 = 0.7,
    sigma_y::Float64 = 0.8,
)
    x = randn(rng, n)
    u = randn(rng, n)
    z = 0.5 .* x .+ gamma_u_z .* u .+ sigma_z .* randn(rng, n)
    logits = -0.2 .+ 0.5 .* x .+ confounding_u_a .* u .+ 0.7 .* z
    probs = 1.0 ./ (1.0 .+ exp.(-logits))
    a = Float64.(rand(rng, n) .< probs)
    w = 0.4 .* x .+ gamma_u_w .* u .+ sigma_w .* randn(rng, n)
    y = 1.0 .+ true_ate .* a .+ confounding_u_y .* u .+ 0.6 .* x .+ sigma_y .* randn(rng, n)
    return DataFrame(X = x, U = u, Z = z, A = a, W = w, Y = y)
end

@testset "Proximal causal inference (identification + bridge 2SLS)" begin
    @testset "ProximalQuery graphical identification" begin
        g, names = _build_valid_proximal_dag()
        q = ProximalQuery(:A, :Y, :Z, :W; covariates = [:X], latent = [:U])
        res = identify(g, q; node_names = names)

        @test res.identifiable === true
        @test res.identification_status === :identified
        @test res.strategy === :proximal_bridge
        @test res.adjustment == [:X]
        @test :proximal_nco_independence in res.assumptions
        @test :proximal_nce_independence in res.assumptions

        # Integer node indices and single-node latent/covariate constructors
        q_int = ProximalQuery(4, 6, 3, 5; covariates = 2, latent = 1)
        res_int = identify(g, q_int)
        @test res_int.identifiable === true
        @test res_int.identification_status === :identified
        @test res_int.strategy === :proximal_bridge
        @test res_int.adjustment == [2]

        # CausalGraph with named vertices and GraphSCM dispatch
        cg = CausalGraph(6)
        for (i, nm) in enumerate(names)
            set_node_prop!(cg, i, :name, nm)
        end
        for e in edges(g)
            add_edge!(cg, src(e), dst(e))
        end
        res_cg = identify(cg, q)
        @test res_cg.identifiable === true
        @test res_cg.strategy === :proximal_bridge

        scm = @scm begin
            U := u
            X := u
            Z := 0.5X + 1.2U + u
            A := 0.5X + 1.5U + 0.7Z + u
            W := 0.4X + 1.3U + u
            Y := 1.5A + 2.0U + 0.6X + u
        end
        res_scm = identify(scm, q)
        @test res_scm.identifiable === true
        @test res_scm.identification_status === :identified

        # W -> Y is permitted by proximal bridge identification (Miao et al. 2018)
        g_wy = copy(g)
        add_edge!(g_wy, 5, 6)  # W -> Y
        res_wy = identify(g_wy, q; node_names = names)
        @test res_wy.identifiable === true
        @test res_wy.identification_status === :identified

        # No observed covariates X
        g_nox = DiGraph(5)  # 1=U, 2=Z, 3=A, 4=W, 5=Y
        for v in (2, 3, 4, 5)
            add_edge!(g_nox, 1, v)
        end
        add_edge!(g_nox, 2, 3)
        add_edge!(g_nox, 3, 5)
        q_nox = ProximalQuery(:A, :Y, :Z, :W; latent = :U)
        res_nox = identify(g_nox, q_nox; node_names = [:U, :Z, :A, :W, :Y])
        @test res_nox.identifiable === true
        @test isempty(res_nox.adjustment)
    end

    @testset "Invalid proximal DAGs fail with clear condition diagnostics" begin
        # 1. Direct Z -> Y edge violates NCE independence Z ⟂ Y | (U, A, X)
        g_zy, names = _build_valid_proximal_dag()
        add_edge!(g_zy, 3, 6)  # Z -> Y
        q = ProximalQuery(:A, :Y, :Z, :W; covariates = [:X], latent = [:U])
        res_zy = identify(g_zy, q; node_names = names)
        @test res_zy.identifiable === false
        @test res_zy.identification_status === :not_identified_by_procedure
        @test :failed_nce_independence in res_zy.assumptions
        @test !(:failed_nco_independence in res_zy.assumptions)
        st_zy = proximal_condition_status(g_zy, q; node_names = names)
        @test !st_zy.nce_independence
        @test occursin("Z ⟂ Y", st_zy.explanation)

        # 2. Direct A -> W edge violates NCO independence W ⟂ (A, Z) | (U, X)
        g_aw, _ = _build_valid_proximal_dag()
        add_edge!(g_aw, 4, 5)  # A -> W
        res_aw = identify(g_aw, q; node_names = names)
        @test res_aw.identifiable === false
        @test res_aw.identification_status === :not_identified_by_procedure
        @test :failed_nco_independence in res_aw.assumptions
        @test !(:failed_nce_independence in res_aw.assumptions)

        # 3. Direct Z -> W edge violates NCO independence
        g_zw, _ = _build_valid_proximal_dag()
        add_edge!(g_zw, 3, 5)  # Z -> W
        res_zw = identify(g_zw, q; node_names = names)
        @test res_zw.identifiable === false
        @test :failed_nco_independence in res_zw.assumptions

        # 4. Missing U -> W edge violates NCO relevance U ⫫̸ W | X
        g_norel_w, _ = _build_valid_proximal_dag()
        rem_edge!(g_norel_w, 1, 5)  # remove U -> W
        res_norel_w = identify(g_norel_w, q; node_names = names)
        @test res_norel_w.identifiable === false
        @test res_norel_w.identification_status === :not_identified_by_procedure
        @test :failed_nco_relevance in res_norel_w.assumptions

        # 5. Missing U -> Z and Z -> A removes U-to-Z relevance given (A, X)
        g_norel_z, _ = _build_valid_proximal_dag()
        rem_edge!(g_norel_z, 1, 3)  # remove U -> Z
        rem_edge!(g_norel_z, 3, 4)  # remove Z -> A
        res_norel_z = identify(g_norel_z, q; node_names = names)
        @test res_norel_z.identifiable === false
        @test :failed_nce_relevance in res_norel_z.assumptions

        # 6. Undeclared latent confounders
        g_ok, _ = _build_valid_proximal_dag()
        q_nolat = ProximalQuery(:A, :Y, :Z, :W; covariates = [:X])
        res_nolat = identify(g_ok, q_nolat; node_names = names)
        @test res_nolat.identifiable === false
        @test :missing_latent_confounders in res_nolat.assumptions

        # 7. Overlapping query roles throw ArgumentError
        @test_throws ArgumentError identify(
            g_ok, ProximalQuery(:A, :Y, :A, :W; covariates = [:X], latent = [:U]);
            node_names = names,
        )
        @test_throws ArgumentError identify(
            g_ok, ProximalQuery(:A, :Y, :Z, :W; covariates = [:X], latent = [:X]);
            node_names = names,
        )
    end

    @testset "run_proximal_gformula point recovery vs biased OLS" begin
        rng = StableRNG(202604)
        true_ate = 1.5
        df = _simulate_proximal_dgp(rng; n = 2500, true_ate = true_ate)

        # Naive OLS ignoring U (and even OLS adjusting for noisy proxy W) are heavily biased
        X_ols = hcat(ones(nrow(df)), df.A, df.X)
        beta_ols = X_ols \ df.Y
        @test abs(beta_ols[2] - true_ate) > 0.5

        X_ols_w = hcat(ones(nrow(df)), df.A, df.W, df.X)
        beta_ols_w = X_ols_w \ df.Y
        @test abs(beta_ols_w[2] - true_ate) > 0.25

        res = run_proximal_gformula(df, :Y, :A, :Z, :W; covariates = [:X])
        @test res.method === :proximal_2sls
        @test res.estimate == res.ate
        @test isapprox(res.ate, res.psi_1 - res.psi_0; atol = 1e-12)
        @test abs(res.psi_1 - (1.0 + true_ate)) < 0.15
        @test abs(res.psi_0 - 1.0) < 0.15
        @test abs(res.ate - true_ate) < 0.15
        @test res.ci_lower <= true_ate <= res.ci_upper
        @test res.se > 0.0
        @test length(res.ic) == nrow(df)
        @test abs(mean(res.ic)) < 1e-12
        @test isapprox(res.se, sqrt(sum(abs2, res.ic) / nrow(df)^2); rtol = 1e-12)
        @test res.first_stage_f > 200.0
        @test length(res.bridge_coef) == 4
        @test isapprox(res.bridge_coef[2], res.ate; rtol = 1e-12)

        # Bridge coefficient for W should recover β_w ≈ 2.0 / 1.3 ≈ 1.5385
        @test abs(res.bridge_coef[3] - (2.0 / 1.3)) < 0.15

        # Scaled contrast treat_val=2, control_val=0 and custom confidence level
        res_2 = run_proximal_gformula(
            df, :Y, :A, :Z, :W;
            covariates = [:X], treat_val = 2.0, control_val = 0.0, level = 0.90,
        )
        @test isapprox(res_2.ate, 2.0 * res.ate; rtol = 1e-12)
        @test isapprox(res_2.se, 2.0 * res.se; rtol = 1e-12)
        @test res_2.ci_upper - res_2.ci_lower < 2.0 * (res.ci_upper - res.ci_lower)

        # No-covariate specification and categorical covariates
        df_nocov = _simulate_proximal_dgp(rng; n = 1500, true_ate = -0.8)
        # In _simulate_proximal_dgp X ~ N(0,1) affects A, W, Z, Y; check no-X DGP cleanly:
        u_only = randn(rng, 1500)
        z_only = 1.2 .* u_only .+ 0.6 .* randn(rng, 1500)
        a_only = Float64.(rand(rng, 1500) .< 1.0 ./ (1.0 .+ exp.(-(1.4 .* u_only .+ 0.7 .* z_only))))
        w_only = 1.3 .* u_only .+ 0.6 .* randn(rng, 1500)
        y_only = 0.5 .- 0.8 .* a_only .+ 1.8 .* u_only .+ 0.7 .* randn(rng, 1500)
        df_pure = DataFrame(Z = z_only, A = a_only, W = w_only, Y = y_only)
        res_pure = run_proximal_gformula(df_pure, :Y, :A, :Z, :W)
        @test abs(res_pure.ate - (-0.8)) < 0.15
        @test length(res_pure.bridge_coef) == 3

        df_cat = copy(df)
        df_cat.site = repeat(["north", "south", "east"], div(nrow(df), 3) + 1)[1:nrow(df)]
        res_cat = run_proximal_gformula(df_cat, :Y, :A, :Z, :W; covariates = [:X, :site])
        @test length(res_cat.bridge_coef) == 6
        @test abs(res_cat.ate - true_ate) < 0.15
    end

    @testset "Identification gating and input validation" begin
        rng = StableRNG(77)
        df = _simulate_proximal_dgp(rng; n = 200, true_ate = 1.0)
        g, names = _build_valid_proximal_dag()
        q = ProximalQuery(:A, :Y, :Z, :W; covariates = [:X], latent = [:U])
        id_ok = identify(g, q; node_names = names)

        res_id = run_proximal_gformula(
            df, :Y, :A, :Z, :W; covariates = [:X], identification = id_ok,
        )
        @test res_id.identification_status === :identified

        cert_ok = identification_certificate(id_ok, :A, :Y)
        res_cert = run_proximal_gformula(
            df, :Y, :A, :Z, :W; covariates = [:X], identification = cert_ok,
        )
        @test isapprox(res_cert.ate, res_id.ate; atol = 1e-12)

        # Refuses non-identified IdentificationResult cleanly with ArgumentError
        g_bad = copy(g)
        add_edge!(g_bad, 3, 6)  # Z -> Y
        id_bad = identify(g_bad, q; node_names = names)
        @test_throws ArgumentError run_proximal_gformula(
            df, :Y, :A, :Z, :W; covariates = [:X], identification = id_bad,
        )
        @test_throws ArgumentError run_proximal_gformula(
            df, :Y, :A, :Z, :W; covariates = [:X], identification = :not_identified_by_procedure,
        )

        # Refuses mismatched query/covariate certificates
        @test_throws ArgumentError run_proximal_gformula(
            df, :Y, :A, :Z, :W; covariates = Symbol[], identification = id_ok,
        )

        # Irrelevant proxy Z (zero covariance with W given A, X) -> singular Q'R -> ArgumentError
        df_irrel = copy(df)
        df_irrel.W .= 0.4 .* df_irrel.X .+ 0.3 .* df_irrel.A .+ 0.0 .* df_irrel.Z
        @test_throws ArgumentError run_proximal_gformula(
            df_irrel, :Y, :A, :Z, :W; covariates = [:X],
        )

        # Missing values -> ArgumentError
        df_miss = allowmissing(df)
        df_miss[1, :W] = missing
        @test_throws ArgumentError run_proximal_gformula(
            df_miss, :Y, :A, :Z, :W; covariates = [:X],
        )
    end

    @testset "40-rep Monte Carlo 95% CI coverage" begin
        n_reps = 40
        true_ate = 1.5
        estimates = Vector{Float64}(undef, n_reps)
        ses = Vector{Float64}(undef, n_reps)
        covered = 0

        for rep in 1:n_reps
            rng = StableRNG(10_000 + rep)
            df = _simulate_proximal_dgp(rng; n = 700, true_ate = true_ate)
            res = run_proximal_gformula(df, :Y, :A, :Z, :W; covariates = [:X])
            estimates[rep] = res.ate
            ses[rep] = res.se
            if res.ci_lower <= true_ate <= res.ci_upper
                covered += 1
            end
        end

        coverage = covered / n_reps
        @test 0.85 <= coverage <= 1.0
        @test abs(mean(estimates) - true_ate) < 0.08
        @test isapprox(std(estimates), mean(ses); rtol = 0.35)
    end
end
