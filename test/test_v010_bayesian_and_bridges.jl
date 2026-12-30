using CausalTargeted
import PSIS
import CausalDynamics
using CategoricalArrays
using DataFrames
using Distributions
using LinearAlgebra
using StableRNGs
using Statistics
using Test

@testset "CausalTargeted v1.0 gap fixes (Part B)" begin
    @testset "Explicit PSIS backends and operational thresholds" begin
        rng = StableRNG(101)
        # Well-behaved Gaussian log-ratios should yield finite weights, khat < 0.7, high ESS
        lr_good = 0.25 .* randn(rng, 1000)
        res_good = CausalTargeted._builtin_psis_smooth_weights(lr_good)
        @test length(res_good.weights) == 1000
        @test all(isfinite, res_good.weights)
        @test all(>=(0.0), res_good.weights)
        @test sum(res_good.weights) ≈ 1.0 atol = 1e-12
        @test isfinite(res_good.khat)
        @test res_good.khat < 0.7
        @test res_good.ess > 400.0

        # Constant log-ratios -> uniform weights, khat = 0, ESS = S
        res_const = CausalTargeted._builtin_psis_smooth_weights(zeros(200))
        @test res_const.weights ≈ fill(1.0 / 200, 200) atol = 1e-12
        @test res_const.khat == 0.0
        @test res_const.ess ≈ 200.0 atol = 1e-10

        # Heavy-tailed Pareto log-ratios (k_true ~ 0.95) -> khat > 0.7 triggers gate
        u = rand(rng, 1500)
        r_heavy = u .^ (-0.95)
        res_heavy = CausalTargeted._builtin_psis_smooth_weights(log.(r_heavy))
        @test isfinite(res_heavy.khat)
        @test res_heavy.khat > 0.7
        @test sum(res_heavy.weights) ≈ 1.0 atol = 1e-12

        # End-to-end PSIS contrast with PSIS.jl already loaded
        N_c = 8
        K_c = 12
        cids = repeat(["c$k" for k in 1:K_c], inner = N_c)
        w_v = randn(rng, K_c * N_c)
        a_v = clamp.(0.4 .* w_v .+ 0.7 .* randn(rng, K_c * N_c), -2.5, 2.5)
        y_v = 0.5 .+ 0.8 .* a_v .- 0.3 .* w_v .+ 0.5 .* randn(rng, K_c * N_c)
        df_g = DataFrame(; cluster = cids, A = a_v, W = w_v, Y = y_v)
        prior_g = ClusterGaussianPrior(;
            mean = zeros(3),
            covariance = 4.0 .* Matrix{Float64}(I, 3, 3),
            residual_shape = 2.5,
            residual_scale = 1.0,
            cluster_shape = 2.5,
            cluster_scale = 0.5,
        )
        fit_g = fit_bayesian_cluster_gcomp(df_g, :Y, :A, [:W]; cluster = :cluster, prior = prior_g)
        pol = smooth_bounded_logit_shift_policy(-3.5, 3.5)
        res_psis = bayesian_policy_contrast(
            fit_g, df_g, pol; deltas = [0.5], n_draws = 1500, rng = StableRNG(102), correction = :psis,
        )
        @test res_psis.metadata.intervals_available == true
        @test res_psis.metadata.uncertainty === :psis_refined_moments
        @test res_psis.metadata.psis_diagnostics.khat < 0.7
        @test res_psis.metadata.psis_diagnostics.ess >= 400.0
        @test res_psis.lower[1] < res_psis.mean[1] < res_psis.upper[1]

        @test res_psis.metadata.psis_diagnostics.backend === :builtin
        @test CausalTargeted.MediationSPI.psis_backend().backend === :builtin
        @test CausalTargeted.MediationSPI.psis_backend(:psisjl).version == Base.pkgversion(PSIS)
        @test_throws ArgumentError CausalTargeted.MediationSPI.psis_backend(:auto)
        @test_throws ArgumentError CausalTargeted._psis_backend(:auto)

        draws = randn(StableRNG(17), 1, 1000)
        tail = -log.(rand(StableRNG(443), 1000))
        summarise(x; kwargs...) = CausalTargeted._psis_weighted_summary(draws, x .* tail; kwargs...)
        default = summarise(0.439)
        external = summarise(0.439; psis_backend=:psisjl)
        @test default.provenance.version == Base.pkgversion(CausalTargeted)
        @test default.provenance.tail_rule === :min_fifth_three_sqrt
        @test external.provenance.backend === :psisjl
        @test external.provenance.version == Base.pkgversion(PSIS)
        @test external.provenance.tail_rule === :psisjl_default
        @test default.ess ≈ 398.09 atol=0.02
        @test :ess_below_minimum in default.failures
        @test !default.passed && all(isnan, default.covariance)
        @test summarise(0.439; psis_backend=:builtin).ess == default.ess
        # The extension's smoothing rule can change between PSIS releases.
        if Base.pkgversion(PSIS) == v"0.9.10"
            @test external.ess ≈ 406.64 atol=0.02
            @test external.passed && all(isfinite, external.covariance)
        end
        # Relax ESS and MCSE together to isolate the strict Pareto shape gate.
        for backend in (:builtin, :psisjl)
            boundary = summarise(0.521; psis_backend=backend, ess_min=100.0, mcse_sd_max=0.1)
            @test boundary.passed == (boundary.khat < 0.7)
            @test (:khat_exceeded in boundary.failures) == !boundary.passed
            if backend === :builtin || Base.pkgversion(PSIS) == v"0.9.10"
                @test boundary.passed == (backend === :psisjl)
            end
            at_limit = summarise(0.521; psis_backend=backend, khat_max=boundary.khat,
                ess_min=boundary.ess, mcse_sd_max=0.1)
            @test at_limit.failures == [:khat_exceeded]
        end
    end

    @testset "Joint Gaussian moments for fitted and unseen sites" begin
        rng = StableRNG(507)
        cl = repeat(1:8, inner=12)
        a = repeat([0.0, 1.0], inner=48)
        y = 0.9 .+ 0.4 .* a .+ randn(rng, 8)[cl] .+ 0.25 .* randn(rng, 96)
        prior = ClusterGaussianPrior(mean=zeros(2), covariance=4.0 * Matrix{Float64}(I, 2, 2),
            cluster_shape=2.5, cluster_scale=0.5, residual_shape=2.5, residual_scale=0.5)
        fit = fit_bayesian_cluster_gcomp(DataFrame(; cl, a, y), :y, :a, Symbol[]; cluster=:cl, prior)
        @test fit.status === :converged
        state = fit.block_state
        S = 100_000
        target = DataFrame(cl=[1, 1, 5, 9, 9, 10], a=[0., 1., 1., 0., 1., 1.])
        X = hcat(ones(6), target.a)
        β = state.beta_mean .+ state.beta_precision_chol.U \ randn(rng, 2, S)
        site_var = fit.cluster_scale / (fit.cluster_shape - 1)
        b = CausalTargeted._sample_cluster_effects_for_data(state, fit.stats_raw.cluster_levels,
            target, :cl, β, fill(site_var, S), rng)
        @test b[1, :] == b[2, :]
        @test b[4, :] == b[5, :]
        # Independent conditional residuals induce off-diagonal marginal covariance via β.
        known = [1, 5]
        C = state.beta_cluster_cov[:, known]
        B = Diagonal(state.cluster_cond_var[known]) + C' * (state.beta_cov \ C)
        joint = zeros(6, 6)
        joint[1:2, 1:2] = state.beta_cov
        joint[1:2, 3:4] = C
        joint[3:4, 1:2] = C'
        joint[3:4, 3:4] = B
        joint[5, 5] = joint[6, 6] = site_var
        @test diag(B) ≈ state.cluster_var[known]
        expected = [state.beta_mean; state.cluster_mean[known]; 0.0; 0.0]
        sampled = [β; b[[1, 3, 4, 6], :]]
        @test maximum(abs, vec(mean(sampled; dims=2)) - expected) < 0.01
        @test maximum(abs, cov(sampled; dims=2) - joint) < 0.01

        design = hcat(X, Matrix{Float64}(I, 4, 4)[[1, 1, 2, 3, 3, 4], :])
        residual = fit.residual_scale / (fit.residual_shape - 1)
        predicted = posterior_predictive(fit, target; n_draws=S, rng=StableRNG(333)).draws
        @test maximum(abs, vec(mean(predicted; dims=2)) - design * expected) < 0.01
        @test maximum(abs, cov(predicted; dims=2) - (design * joint * design' + residual * I)) < 0.015
        @test var(predicted[1, :]) ≈ dot(X[1, :], state.beta_cov * X[1, :]) +
            2dot(X[1, :], C[:, 1]) + state.cluster_var[1] + residual rtol=0.03
    end

    @testset "2. Public posterior_predictive API for Gaussian & Hurdle cluster models" begin
        rng = StableRNG(201)
        K, n_k = 12, 10
        N = K * n_k
        cluster = repeat(["k$j" for j in 1:K], inner = n_k)
        W = randn(rng, N)
        A = clamp.(0.3 .* W .+ 0.7 .* randn(rng, N), -2.5, 2.5)
        log_effort = log.(0.8 .+ 3.0 .* rand(rng, N))
        b_g = repeat(0.4 .* randn(rng, K), inner = n_k)
        Y_g = 1.0 .+ 0.8 .* A .- 0.4 .* W .+ b_g .+ 0.5 .* randn(rng, N)
        df_g = DataFrame(; cluster, A, W, Y = Y_g)

        prior_g = ClusterGaussianPrior(;
            mean = zeros(3),
            covariance = 4.0 .* Matrix{Float64}(I, 3, 3),
            residual_shape = 2.5,
            residual_scale = 1.0,
            cluster_shape = 2.5,
            cluster_scale = 0.5,
        )
        fit_g = fit_bayesian_cluster_gcomp(df_g, :Y, :A, [:W]; cluster = :cluster, prior = prior_g)
        ppc_g = posterior_predictive(fit_g, df_g; n_draws = 150, rng = StableRNG(202))
        @test size(ppc_g.draws) == (N, 150)
        @test all(isfinite, ppc_g.draws)
        @test abs(ppc_g.summary.observed_mean - ppc_g.summary.predicted_mean) < 0.5
        @test ppc_g.summary.observed_zero_rate == 0.0
        @test ppc_g.summary.predicted_zero_rate == 0.0
        @test ppc_g.summary.predicted_quantiles.q05 < ppc_g.summary.predicted_quantiles.q50 <
              ppc_g.summary.predicted_quantiles.q95
        @test ppc_g.summary.n_obs == N
        @test ppc_g.summary.n_draws == 150

        # New/unseen clusters & missing outcome column still work cleanly
        df_new = DataFrame(cluster = ["new1", "new1", "new2", "new2"], A = [0.0, 1.0, -1.0, 0.5], W = zeros(4))
        ppc_new = posterior_predictive(fit_g, df_new; n_draws = 40, rng = StableRNG(203))
        @test size(ppc_new.draws) == (4, 40)
        @test isnan(ppc_new.summary.observed_mean)
        @test isfinite(ppc_new.summary.predicted_mean)

        # Hurdle PPC (NB2 with effort offset, plus lognormal hurdle)
        b1 = repeat(0.35 .* randn(rng, K), inner = n_k)
        b2 = repeat(0.25 .* randn(rng, K), inner = n_k)
        Y_nb = Vector{Int}(undef, N)
        Y_ln = Vector{Float64}(undef, N)
        for i in 1:N
            p1 = 1.0 / (1.0 + exp(-(0.3 + 0.7 * A[i] - 0.3 * W[i] + b1[i])))
            if rand(rng) >= p1
                Y_nb[i] = 0
                Y_ln[i] = 0.0
            else
                μ = exp(clamp(-0.2 + 0.6 * A[i] - 0.25 * W[i] + b2[i] + log_effort[i], -4.0, 4.0))
                y = 0
                while y == 0
                    y = rand(rng, NegativeBinomial(2.5, 2.5 / (2.5 + μ)))
                end
                Y_nb[i] = y
                Y_ln[i] = exp(0.8 + 0.6 * A[i] - 0.25 * W[i] + b2[i] + log_effort[i] + 0.6 * randn(rng))
            end
        end
        df_h_nb = DataFrame(; cluster, A, W, log_effort, Y = Y_nb)
        df_h_ln = DataFrame(; cluster, A, W, log_effort, Y = Y_ln)

        prior_h_nb = ClusterHurdlePrior(;
            presence = ClusterLogisticPrior(;
                mean = zeros(3), covariance = 4.0 .* Matrix{Float64}(I, 3, 3),
                cluster_shape = 2.5, cluster_scale = 0.5,
            ),
            intensity = ClusterCountPrior(;
                mean = zeros(3), covariance = 4.0 .* Matrix{Float64}(I, 3, 3),
                cluster_shape = 2.5, cluster_scale = 0.5,
            ),
        )
        fit_h_nb = fit_bayesian_cluster_hurdle(
            df_h_nb, :Y, :A, [:W]; cluster = :cluster, prior = prior_h_nb,
            family = :nb2, offset = :log_effort,
        )
        ppc_h_nb = posterior_predictive(fit_h_nb, df_h_nb; n_draws = 150, offset = :empirical, rng = StableRNG(204))
        @test size(ppc_h_nb.draws) == (N, 150)
        @test all(>=(0.0), ppc_h_nb.draws)
        @test abs(ppc_h_nb.summary.observed_zero_rate - ppc_h_nb.summary.predicted_zero_rate) < 0.15
        @test abs(ppc_h_nb.summary.observed_mean - ppc_h_nb.summary.predicted_mean) < 2.0
        @test ppc_h_nb.summary.predicted_quantiles.q95 <= ppc_h_nb.summary.predicted_quantiles.q99

        prior_h_ln = ClusterHurdlePrior(;
            presence = prior_h_nb.presence,
            intensity = prior_g,
        )
        fit_h_ln = fit_bayesian_cluster_hurdle(
            df_h_ln, :Y, :A, [:W]; cluster = :cluster, prior = prior_h_ln,
            family = :lognormal, offset = :log_effort,
        )
        ppc_h_ln = posterior_predictive(fit_h_ln, df_h_ln; n_draws = 150, offset = :empirical, rng = StableRNG(205))
        @test size(ppc_h_ln.draws) == (N, 150)
        @test all(>=(0.0), ppc_h_ln.draws)
        @test abs(ppc_h_ln.summary.observed_zero_rate - ppc_h_ln.summary.predicted_zero_rate) < 0.15
    end

    @testset "3. Categorical covariates (String, Symbol, CategoricalValue) & :empirical offset" begin
        rng = StableRNG(301)
        K, n_k = 10, 12
        N = K * n_k
        cluster = repeat(["cl$k" for k in 1:K], inner = n_k)
        sex_str = rand(rng, ["F", "M"], N)
        sex_sym = Symbol.(sex_str)
        sex_cat = categorical(sex_str; levels = ["F", "M"])
        sex_cat_vec = collect(sex_cat) # Vector{CategoricalValue} without refpool
        arm_str = rand(rng, ["R", "SS", "SC"], N)
        A = clamp.(randn(rng, N), -2.5, 2.5)
        log_effort = log.(1.0 .+ 3.0 .* rand(rng, N))

        is_M = Float64.(sex_str .== "M")
        is_SC = Float64.(arm_str .== "SC")
        is_SS = Float64.(arm_str .== "SS")
        Y_g = 0.5 .+ 0.7 .* A .+ 0.6 .* is_M .- 0.4 .* is_SS .+ 0.5 .* is_SC .+ 0.4 .* randn(rng, N)

        # Numeric-equivalent manual dummy encoding as reference
        df_num = DataFrame(; cluster, A, is_M, is_SS, is_SC, Y = Y_g)
        df_str = DataFrame(; cluster, A, sex = sex_str, arm = arm_str, Y = Y_g)
        df_sym = DataFrame(; cluster, A, sex = sex_sym, arm = Symbol.(arm_str), Y = Y_g)
        df_cval = DataFrame(; cluster, A, sex = sex_cat_vec, arm = collect(categorical(arm_str; levels = ["R", "SC", "SS"])), Y = Y_g)

        prior_5 = ClusterGaussianPrior(;
            mean = zeros(5),
            covariance = 4.0 .* Matrix{Float64}(I, 5, 5),
            residual_shape = 2.5,
            residual_scale = 1.0,
            cluster_shape = 2.5,
            cluster_scale = 0.5,
        )

        fit_str = fit_bayesian_cluster_gcomp(df_str, :Y, :A, [:sex, :arm]; cluster = :cluster, prior = prior_5)
        fit_sym = fit_bayesian_cluster_gcomp(df_sym, :Y, :A, [:sex, :arm]; cluster = :cluster, prior = prior_5)
        fit_cval = fit_bayesian_cluster_gcomp(df_cval, :Y, :A, [:sex, :arm]; cluster = :cluster, prior = prior_5)
        @test fit_str.converged && fit_sym.converged && fit_cval.converged
        @test length(fit_str.posterior_mean) == 5
        @test fit_str.posterior_mean ≈ fit_cval.posterior_mean atol = 1e-12

        pol = smooth_bounded_logit_shift_policy(-3.5, 3.5)
        res_str = bayesian_policy_contrast(fit_str, df_str, pol; deltas = [0.5], n_draws = 300, rng = StableRNG(302))
        res_sym = bayesian_policy_contrast(fit_sym, df_sym, pol; deltas = [0.5], n_draws = 300, rng = StableRNG(302))
        res_cval = bayesian_policy_contrast(fit_cval, df_cval, pol; deltas = [0.5], n_draws = 300, rng = StableRNG(302))
        @test isfinite(res_str.mean[1]) && isfinite(res_sym.mean[1]) && isfinite(res_cval.mean[1])

        # Hurdle with categorical covariates + :empirical offset
        Y_h = [rand(rng) < 0.7 ? max(1, round(Int, exp(0.4 + 0.5 * A[i] + 0.4 * is_M[i] + log_effort[i] + 0.3 * randn(rng)))) : 0 for i in 1:N]
        df_h = DataFrame(; cluster, A, sex = sex_sym, arm = categorical(arm_str; levels = ["R", "SS", "SC"]), log_effort, Y = Y_h)
        prior_h5 = ClusterHurdlePrior(;
            presence = ClusterLogisticPrior(;
                mean = zeros(5), covariance = 4.0 .* Matrix{Float64}(I, 5, 5),
                cluster_shape = 2.5, cluster_scale = 0.5,
            ),
            intensity = prior_5,
        )
        fit_h = fit_bayesian_cluster_hurdle(
            df_h, :Y, :A, [:sex, :arm]; cluster = :cluster, prior = prior_h5,
            family = :lognormal, offset = :log_effort,
        )
        @test fit_h.converged
        res_emp = bayesian_policy_contrast(
            fit_h, df_h, pol; deltas = [0.5], n_draws = 400, rng = StableRNG(303), offset = :empirical,
        )
        res_col = bayesian_policy_contrast(
            fit_h, df_h, pol; deltas = [0.5], n_draws = 400, rng = StableRNG(303), offset = :log_effort,
        )
        @test res_emp.metadata.contrast_offset_mode === :empirical
        @test res_emp.metadata.contrast_offset_column === :log_effort
        @test res_emp.overall.mean ≈ res_col.overall.mean atol = 1e-12
        @test res_emp.intensity.mean ≈ res_col.intensity.mean atol = 1e-12

        # offset = :empirical errors clearly when model has no fit_offset column
        fit_h_no_off = fit_bayesian_cluster_hurdle(
            df_h, :Y, :A, [:sex, :arm]; cluster = :cluster, prior = prior_h5, family = :lognormal,
        )
        @test_throws ArgumentError bayesian_policy_contrast(
            fit_h_no_off, df_h, pol; deltas = [0.5], offset = :empirical,
        )
    end

    @testset "4. CausalDynamics.joint_uncertainty bridges & joint_uncertainty_from_hurdle" begin
        # 4a. LongitudinalPPIResult -> CausalDynamics.JointUncertainty
        rng = StableRNG(401)
        n = 120
        y1 = Float64.(rand(rng, n) .< 0.35)
        y2 = Vector{Union{Missing, Float64}}(undef, n)
        p2 = fill(0.75, n)
        pred1 = y1 .+ 0.1 .* randn(rng, n)
        pred2 = Float64.(rand(rng, n) .< 0.45) .+ 0.1 .* randn(rng, n)
        for i in 1:n
            val2 = Float64(rand(rng) < (0.3 + 0.25 * y1[i]))
            y2[i] = rand(rng) < p2[i] ? val2 : missing
        end
        df_ppi = DataFrame(; y1, y2, p1 = ones(n), p2, pred1, pred2)
        spec = LongitudinalPPISpec(;
            outcomes = [:y1, :y2],
            predictions = [:pred1, :pred2],
            structurally_observed = [1],
            observation = KnownObservation([:p1, :p2]),
            target = VisitMeans(),
        )
        ppi_fit = run_longitudinal_ppi(df_ppi, spec; method = :va_ppi_f)

        ju_cov = CausalDynamics.joint_uncertainty(ppi_fit; retain = :covariance)
        @test ju_cov isa CausalDynamics.JointUncertainty
        @test ju_cov.status === :available
        @test ju_cov.labels == [:y1, :y2]
        @test ju_cov.estimate ≈ ppi_fit.estimate
        @test CausalDynamics.joint_covariance(ju_cov) ≈ ppi_fit.covariance atol = 1e-12
        diff_ju = CausalDynamics.contrast_uncertainty(ju_cov, (y1 = -1.0, y2 = 1.0); label = :change)
        @test diff_ju.estimate[1] ≈ ppi_fit.estimate[2] - ppi_fit.estimate[1]

        ju_inf = CausalDynamics.joint_uncertainty(
            ppi_fit; retain = :influence, context = (population = :study_cohort,),
        )
        @test ju_inf.status === :available
        @test ju_inf.metadata.source === :influence
        @test ju_inf.metadata.context.population === :study_cohort
        @test size(ju_inf.rows) == size(ppi_fit.ic)

        @test_throws ArgumentError CausalDynamics.joint_uncertainty(ppi_fit; retain = :invalid_mode)

        # 4b. joint_uncertainty_from_hurdle on two-part discrete LMTP contrast
        df_lmtp = DataFrame(
            arm = repeat(["R", "SS", "SC"], 40),
            w = randn(rng, 120),
            pres = Int.(rand(rng, 120) .< 0.65),
        )
        df_lmtp.intens = [df_lmtp.pres[i] == 1 ? 1.5 + 0.4 * (df_lmtp.arm[i] == "SS") + 0.3 * randn(rng) : 0.0 for i in 1:120]
        res_tp = run_two_part_discrete_lmtp_contrast(
            df_lmtp, :arm;
            presence = :pres, intensity = :intens,
            arm_hi = "SS", arm_ref = "R", levels = ["R", "SS", "SC"],
            baseline = [:w], folds = 2, weight_truncation = false, rng = StableRNG(402),
        )
        ju_h = joint_uncertainty_from_hurdle(
            res_tp.presence, res_tp.intensity; label_prefix = "fec",
        )
        @test ju_h isa CausalDynamics.JointUncertainty
        @test ju_h.status === :available
        @test ju_h.labels == [:fec_presence, :fec_intensity]
        @test ju_h.estimate ≈ [res_tp.presence.estimate, res_tp.intensity.estimate]
        Σ_h = CausalDynamics.joint_covariance(ju_h)
        @test Σ_h[1, 1] ≈ res_tp.presence.se^2 atol = 1e-12
        @test Σ_h[2, 2] ≈ res_tp.intensity.se^2 atol = 1e-12
        @test Σ_h[1, 2] == 0.0 # different n (full vs positive-only) -> conditional orthogonality

        # Aligned-IC hurdle parts preserve empirical cross-covariance
        n_al = 80
        ic1 = randn(rng, n_al)
        ic2 = 0.6 .* ic1 .+ 0.8 .* randn(rng, n_al)
        r_al1 = (estimate = 0.2, se = std(ic1) / sqrt(n_al), ic = ic1, inference_status = :available)
        r_al2 = (estimate = 0.5, se = std(ic2) / sqrt(n_al), ic = ic2, inference_status = :available)
        ju_al = joint_uncertainty_from_hurdle(r_al1, r_al2)
        Σ_al = CausalDynamics.joint_covariance(ju_al)
        @test abs(Σ_al[1, 2]) > 0.0
        @test isposdef(Symmetric(Σ_al))

        # Withheld uncertainty propagates cleanly without fabricating covariance
        r_bad = (estimate = 0.1, se = NaN, inference_status = :truncated_weights)
        ju_bad = joint_uncertainty_from_hurdle(r_bad, r_al2)
        @test ju_bad.status === :truncated_weights
        @test CausalDynamics.joint_covariance(ju_bad) === nothing
    end
end
