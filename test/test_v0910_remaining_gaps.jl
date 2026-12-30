using Test
using CausalDynamics
using CausalTargeted
using DataFrames
using Distributions
using LinearAlgebra
using StableRNGs
using Statistics

@testset "CausalTargeted v0.9.10 remaining audit gaps" begin
    @testset "1. Partial interference: blocked variance and targeted allocation" begin
        rng = StableRNG(9101)
        B = 4
        K_per_block = 3
        K = B * K_per_block
        n_k = 18
        rows = NamedTuple[]
        for b in 1:B
            b_eff = 0.25 * (b - 2.5)
            for j in 1:K_per_block
                cid = (b - 1) * K_per_block + j
                for i in 1:n_k
                    x = randn(rng)
                    score = 0.8 * x + 0.5 * randn(rng)
                    p_trt = 1.0 / (1.0 + exp(-(-0.2 + 0.6 * score)))
                    a = rand(rng) < p_trt ? 1 : 0
                    y = 0.5 + b_eff + 0.4 * a + 0.2 * x + 0.3 * randn(rng)
                    push!(rows, (; block = "B$b", cluster = cid, x, score, a, y))
                end
            end
        end
        df = DataFrame(rows)

        res_unb = run_partial_interference(df, :y, :a, [:x]; cluster = :cluster,
            allocation_probs = (0.3, 0.6))
        res_blk = run_partial_interference(df, :y, :a, [:x]; cluster = :cluster,
            blocks = :block, allocation_probs = (0.3, 0.6))
        for mode in (:covariance, :influence)
            u = joint_uncertainty_from_partial_interference(res_blk; retain = mode)
            v = [1., 0., 1., -1., 0.]
            @test abs(dot(v, u.covariance * v)) < 1e-14
            @test sqrt(u.covariance[1, 1]) ≈ res_blk.direct_alpha1.se
            mode === :influence && @test u.ids == res_blk.cluster_ids
        end
        @test res_blk.n_blocks == B
        @test res_blk.direct_alpha1.df == K - B
        @test res_unb.direct_alpha1.df == K - 1
        @test isapprox(res_blk.direct_alpha1.estimate, res_unb.direct_alpha1.estimate; atol = 1e-12)
        @test isfinite(res_blk.direct_alpha1.se) && res_blk.direct_alpha1.se > 0

        res_tgt = run_partial_interference(df, :y, :a, [:x]; cluster = :cluster,
            blocks = :block, allocation = :targeted, target_scores = :score,
            target_strength = 1.0, allocation_probs = (0.3, 0.6))
        @test res_tgt.allocation === :targeted
        @test isfinite(res_tgt.direct_alpha1.estimate)
        @test isfinite(res_tgt.indirect.estimate)
        @test res_tgt.propensity_diagnostics.cluster_ess > 0

        @test_throws ArgumentError run_partial_interference(df, :y, :a; cluster = :cluster,
            allocation = :targeted)
    end

    @testset "Enumerated assignments under trait targeting" begin
        df = DataFrame(cluster = repeat(1:40, inner = 2),
                       a = repeat([0, 0, 0, 1, 1, 0, 1, 1], 10),
                       score = repeat([0., 1.], 40))
        df.y = copy(df.score)
        targeted(strength) = run_partial_interference(df, :y, :a;
            cluster = :cluster, allocation = :targeted, target_scores = :score,
            target_strength = strength, allocation_probs = (0.3, 0.6))
        null_fit = targeted(1.0)
        for e in (:direct_alpha0, :direct_alpha1, :indirect, :total, :overall)
            @test abs(getproperty(null_fit, e).estimate) < 1e-12
        end
        for strength in (0., 10., 100., -100.), alpha in (1e-10, 0.01, 0.95, 1 - 1e-10)
            p = CausalTargeted._solve_targeted_probs([0., 1.], alpha, strength, 1e-3)
            @test mean(p) ≈ alpha atol = 2e-15 rtol = 1e-13
            @test all(x -> 0 < x < 1, p)
            # Integrate the actual assignment count and the trait-weighted
            # count over all four possible joint assignments.
            law = [(1-p[1]) * (1-p[2]), (1-p[1]) * p[2], p[1] * (1-p[2]), p[1] * p[2]]
            @test dot(law, [0., 0.5, 0.5, 1.]) ≈ alpha atol = 2e-15
        end
        edge = (1e-7, 1 - 1e-7)
        extreme(strength) = run_partial_interference(df, :y, :a;
            cluster = :cluster, allocation = :targeted, target_scores = :score,
            target_strength = strength, allocation_probs = edge)
        sharp = extreme(100.)
        @test abs(sharp.total.estimate) < 1e-12
        @test abs(sharp.overall.estimate) < 1e-12
        peer = df.a[repeat([2, 1], 40) .+ repeat(0:2:78, inner = 2)]
        df.y .+= 2 .* df.a .+ 3 .* peer
        fit = targeted(1.0)
        @test fit.direct_alpha1.estimate ≈ 2
        @test fit.indirect.estimate ≈ 0.9
        @test fit.total.estimate ≈ 2.9
        @test fit.overall.estimate ≈ 1.5
        tilted = extreme(100.)
        @test tilted.direct_alpha1.estimate ≈ 2
        @test tilted.indirect.estimate ≈ 3 * (edge[2] - edge[1])
        @test tilted.overall.estimate ≈ 5 * (edge[2] - edge[1])
        for effect in (:direct_alpha1, :indirect, :total, :overall)
            component = getproperty(tilted, effect)
            @test all(isfinite, component.cluster_ic)
            @test component.se ≈ std(component.cluster_ic) / sqrt(tilted.K)
        end
        edge_uniform = extreme(0.)
        edge_bernoulli = run_partial_interference(df, :y, :a;
            cluster = :cluster, allocation_probs = edge)
        @test edge_uniform.direct_alpha1.cluster_ic ≈ edge_bernoulli.direct_alpha1.cluster_ic
        @test edge_uniform.indirect.cluster_ic ≈ edge_bernoulli.indirect.cluster_ic
        uniform = targeted(0.0)
        bernoulli = run_partial_interference(df, :y, :a;
            cluster = :cluster, allocation_probs = (0.3, 0.6))
        @test uniform.total.cluster_ic ≈ bernoulli.total.cluster_ic atol = 1e-12
    end

    @testset "2. Bayesian cluster hurdle: joint multi-arm contrasts (bayesian_arm_contrasts)" begin
        rng = StableRNG(9102)
        K = 9
        n_k = 20
        arms_cycle = repeat(["R", "SS", "SC"], inner = 3)
        rows = NamedTuple[]
        for k in 1:K
            arm = arms_cycle[k]
            b1 = 0.2 * randn(rng)
            b2 = 0.15 * randn(rng)
            for i in 1:n_k
                x = randn(rng)
                eff = 0.5 + rand(rng)
                log_eff = log(eff)
                a_ss = arm == "SS" ? 1.0 : 0.0
                a_sc = arm == "SC" ? 1.0 : 0.0
                p_pos = 1.0 / (1.0 + exp(-(0.3 + 0.5 * a_ss - 0.3 * a_sc + 0.3 * x + b1)))
                y = if rand(rng) < p_pos
                    μ = exp(0.8 + 0.3 * a_ss - 0.2 * a_sc + 0.2 * x + b2 + log_eff)
                    max(1, rand(rng, Poisson(μ)))
                else
                    0
                end
                push!(rows, (; cluster = "G$k", arm, x, log_eff, y))
            end
        end
        df = DataFrame(rows)

        # Design: intercept + 2 arm dummies (SC, SS) + x => p = 4
        prior_h = ClusterHurdlePrior(
            ClusterLogisticPrior(; mean = zeros(4), covariance = 4.0 * Matrix{Float64}(I, 4, 4),
                cluster_shape = 2.5, cluster_scale = 0.5),
            ClusterCountPrior(; mean = zeros(4), covariance = 4.0 * Matrix{Float64}(I, 4, 4),
                cluster_shape = 2.5, cluster_scale = 0.5),
        )
        fit = fit_bayesian_cluster_hurdle(df, :y, :arm, [:x];
            cluster = :cluster, prior = prior_h, family = :poisson, offset = :log_eff)
        @test fit.status === :converged

        ac = bayesian_arm_contrasts(fit, df; reference = "R", arms = ["SS", "SC"],
            n_draws = 300, rng = StableRNG(9103), offset = :empirical)
        @test ac.contrast_labels == [:SS_vs_R, :SC_vs_R]
        @test length(ac.overall.mean) == 2
        @test size(ac.overall.covariance) == (2, 2)
        @test size(ac.presence.covariance) == (2, 2)
        @test size(ac.intensity.covariance) == (2, 2)
        @test all(isfinite, ac.overall.mean)
        @test all(isfinite, ac.presence.mean)
        @test ac.metadata.functional === :multi_arm_contrasts
        @test ac.metadata.contrast_offset_mode === :empirical
    end

    @testset "3. Joint uncertainty bridges for discrete LMTP and partial interference" begin
        rng = StableRNG(9104)
        n = 120
        cl = repeat(1:12, inner = 10)
        x = randn(rng, n)
        arm = repeat(["R", "SS", "SC"], inner = 40)
        y = Float64.(rand(rng, n) .< (1.0 ./ (1.0 .+ exp.(-(0.2 .* x .+ 0.5 .* (arm .== "SS"))))))
        df = DataFrame(; cluster = cl, x, arm, y)

        r_ss = run_discrete_lmtp_contrast(df, :arm, :y;
            arm_hi = "SS", arm_ref = "R", levels = ["R", "SS", "SC"],
            baseline = [:x], folds = 3, family_outcome = :binomial,
            learners_outcome = (:logistic, :mean), learners_trt = (:logistic, :mean),
            weight_truncation = false, cluster = :cluster, rng = StableRNG(9105))
        r_sc = run_discrete_lmtp_contrast(df, :arm, :y;
            arm_hi = "SC", arm_ref = "R", levels = ["R", "SS", "SC"],
            baseline = [:x], folds = 3, family_outcome = :binomial,
            learners_outcome = (:logistic, :mean), learners_trt = (:logistic, :mean),
            weight_truncation = false, cluster = :cluster, rng = StableRNG(9105))

        ju_lmtp = joint_uncertainty_from_lmtp_contrast([r_ss, r_sc];
            labels = [:SS_vs_R, :SC_vs_R])
        @test ju_lmtp.status === :available
        @test size(ju_lmtp.covariance) == (2, 2)
        @test isapprox(sqrt(ju_lmtp.covariance[1, 1]), r_ss.se; rtol = 1e-10)
        diff_arms = contrast_uncertainty(ju_lmtp, (SS_vs_R = 1.0, SC_vs_R = -1.0); label = :SS_vs_SC)
        @test isfinite(diff_arms.covariance[1, 1]) && diff_arms.covariance[1, 1] >= 0

        sums = [sum(r.ic[r.cluster .== g]) for g in unique(cl), r in (r_ss, r_sc)]
        expected = sums' * sums * (12 / 11) / n^2
        @test ju_lmtp.covariance ≈ expected
        perm = reverse(1:n)
        swapped = merge(r_sc, (; cluster = cl[perm], ic = r_sc.ic[perm]))
        retained = joint_uncertainty_from_lmtp_contrast([r_ss, swapped]; retain = :influence)
        @test retained.covariance ≈ expected
        @test retained.ids == unique(cl)
        @test retained.metadata.context.unit === :cluster
        bad = merge(r_sc, (; cluster = cl .+ 1))
        @test joint_uncertainty_from_lmtp_contrast([r_ss, bad]).status === :unavailable
        relabel(r) = merge(r, (; cluster = string.("site-", r.cluster)))
        @test joint_uncertainty_from_lmtp_contrast(relabel.([r_ss, r_sc])).covariance ≈ expected
        # The finite-cluster correction uses the subject count of each fit,
        # even when sites have unequal numbers of observed members.
        unequal = (; covariance_kind = :cluster, estimate = 1.0, se = sqrt(14 * 1.5 / 16),
                     cluster = [:a, :a, :b, :c], ic = [2., 1., -1., -2.])
        uj = joint_uncertainty_from_lmtp_contrast([unequal, unequal])
        @test uj.covariance ≈ fill(unequal.se^2, 2, 2)
        df.id = string.("subject-", 1:n)
        identical = run_discrete_lmtp_contrast(df, :arm, :y;
            arm_hi = "SS", arm_ref = "SS", levels = ["R", "SS", "SC"], unit_id = :id)
        @test identical.unit_ids == df.id
        @test joint_uncertainty_from_lmtp_contrast([identical, identical]).covariance == zeros(2, 2)
        fake = (; estimate = 1.0, se = 0.2, ic = [-0.2, 0.2])
        @test joint_uncertainty_from_lmtp_contrast([fake, fake]).status === :unavailable
        named = merge(fake, (; unit_ids = ["a", "b"]))
        reversed = merge(fake, (; unit_ids = ["b", "a"], ic = reverse(fake.ic)))
        @test joint_uncertainty_from_lmtp_contrast([named, reversed]).covariance ≈ fill(0.04, 2, 2)

        # Partial interference bridge
        df_pi = DataFrame(;
            cluster = repeat(1:10, inner = 15),
            a = Int.(rand(rng, 150) .< 0.45),
            x = randn(rng, 150),
            y = randn(rng, 150),
        )
        pi_res = run_partial_interference(df_pi, :y, :a, [:x]; cluster = :cluster)
        ju_pi = joint_uncertainty_from_partial_interference(pi_res)
        @test ju_pi.status === :available
        @test size(ju_pi.covariance) == (5, 5)
        @test isapprox(sqrt(ju_pi.covariance[1, 1]), pi_res.direct_alpha1.se; rtol = 1e-10)
        ju_pi_inf = joint_uncertainty_from_partial_interference(pi_res; retain = :influence)
        @test ju_pi_inf.status === :available
    end
end
