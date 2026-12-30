module V10GapFixesPartATests

using CausalTargeted
using DataFrames
using Distributions
using LinearAlgebra
using StableRNGs
using Statistics
using Test

const CT = CausalTargeted

@testset "v1.0 gap fixes Part A" begin
    @testset "Sequential & survival LMTP tiny-sample guards (:insufficient_sample)" begin
        unclamped = additive_shift_policy(; scale = "raw", lower_q = 0.0, upper_q = 1.0)
        pol_disc = discrete_recode_policy(Dict("0" => "1"); levels = ["0", "1"])

        # Empty sample (n = 0)
        df0 = DataFrame(W = Float64[], A1 = Float64[], A2 = Float64[], Y = Float64[])
        res0 = run_sequential_lmtp(
            df0, [:A1, :A2], :Y;
            baseline = [:W], shift = unclamped, folds = 2,
            learners = (:glm, :mean), weight_truncation = false,
        )
        @test res0.inference_status === :insufficient_sample
        @test isnan(res0.estimate) && isnan(res0.se)
        @test isnan(res0.ci_lower) && isnan(res0.ci_upper)

        # Singleton sample (n = 1)
        df1 = DataFrame(W = [0.2], A1 = [0.5], A2 = [0.1], Y = [1.0])
        res1 = run_sequential_lmtp(
            df1, [:A1, :A2], :Y;
            baseline = [:W], shift = unclamped, folds = 2,
            learners = (:glm, :mean), weight_truncation = false,
        )
        @test res1.inference_status === :insufficient_sample
        @test isnan(res1.se) && isnan(res1.ci_lower) && isnan(res1.ci_upper)

        # n < max(2, folds) (n = 3, folds = 5) for continuous and discrete sequential LMTP
        df3 = DataFrame(
            W = [0.1, -0.2, 0.3],
            A1 = [0.5, 1.0, 0.2],
            A2 = [0.3, 0.8, 0.1],
            Y = [1.1, 1.5, 0.9],
        )
        res3 = run_sequential_lmtp(
            df3, [:A1, :A2], :Y;
            baseline = [:W], shift = unclamped, folds = 5,
            learners = (:glm, :mean), weight_truncation = false,
        )
        @test res3.inference_status === :insufficient_sample
        @test isnan(res3.se) && isnan(res3.ci_lower) && isnan(res3.ci_upper)

        df3_disc = DataFrame(
            W = [0.1, -0.2, 0.3],
            A1 = ["0", "1", "0"],
            A2 = ["1", "0", "1"],
            Y = [1.0, 2.0, 1.5],
        )
        res3_disc = run_sequential_lmtp(
            df3_disc, [:A1, :A2], :Y;
            baseline = [:W], policies = pol_disc, folds = 5,
            learners = (:glm, :mean), weight_truncation = false,
        )
        @test res3_disc.inference_status === :insufficient_sample
        @test isnan(res3_disc.se) && isnan(res3_disc.ci_lower) && isnan(res3_disc.ci_upper)

        # Survival LMTP tiny-sample guard (n = 1 and n = 3 with folds = 5)
        df1_surv = DataFrame(W = [0.1], A1 = ["0"], A2 = ["1"], S1 = [1.0], S2 = [1.0])
        rs1 = run_survival_lmtp(
            df1_surv, [:A1, :A2], [:S1, :S2];
            baseline = [:W], policies = pol_disc, folds = 2,
            learners = (:glm, :mean), weight_truncation = false,
        )
        @test rs1.inference_status === :insufficient_sample
        @test isnan(rs1.se) && isnan(rs1.ci_lower) && isnan(rs1.ci_upper)

        df3_surv = DataFrame(
            W = [0.1, -0.2, 0.3],
            A1 = ["0", "1", "0"],
            A2 = ["1", "0", "1"],
            S1 = [1.0, 1.0, 0.0],
            S2 = [1.0, 0.0, 0.0],
        )
        rs3 = run_survival_lmtp(
            df3_surv, [:A1, :A2], [:S1, :S2];
            baseline = [:W], policies = pol_disc, folds = 5,
            learners = (:glm, :mean), weight_truncation = false,
        )
        @test rs3.inference_status === :insufficient_sample
        @test isnan(rs3.se) && isnan(rs3.ci_lower) && isnan(rs3.ci_upper)
    end

    @testset "Sequential LMTP concentrated weights gate" begin
        rng = StableRNG(801)
        n = 120
        W = randn(rng, n)
        A1 = 0.4 .* W .+ 0.35 .* randn(rng, n)
        A2 = 0.4 .* A1 .+ 0.35 .* randn(rng, n)
        Y = 1.0 .+ 0.5 .* A2 .+ 0.3 .* A1 .+ 0.2 .* W .+ 0.5 .* randn(rng, n)
        df = DataFrame(; W, A1, A2, Y)
        unclamped = additive_shift_policy(; scale = "raw", lower_q = 0.0, upper_q = 1.0)

        # Extreme shift induces severe cumulative weight concentration (ess < 2 or max_weight > 1e3)
        res = run_sequential_lmtp(
            df, [:A1, :A2], :Y;
            baseline = [:W],
            delta = 4.0,
            shift = unclamped,
            folds = 3,
            learners = (:glm, :mean),
            weight_truncation = false,
            rng = StableRNG(802),
        )
        cwd = res.cumulative_weight_diagnostics
        @test cwd.concentrated === true
        @test cwd.max_squared_weight_share > 0.5 || cwd.ess < 2.0 || cwd.max_weight > 1e3
        @test res.inference_status === :concentrated_weights
        @test isnan(res.ci_lower) && isnan(res.ci_upper)
        if cwd.ess < 2.0
            @test isnan(res.se)
        else
            @test isfinite(res.se)
        end
    end

    @testset "Cluster-robust SEs and fold_groups in sequential & survival LMTP" begin
        rng = StableRNG(811)
        G = 24
        m = 5
        n = G * m
        cluster_id = repeat(1:G; inner = m)
        fold_grp = repeat(1:4; inner = div(n, 4))  # 6 clusters per fold group
        W = randn(rng, n)
        re = repeat(0.6 .* randn(rng, G); inner = m)
        A1 = 0.4 .* W .+ 0.6 .* randn(rng, n)
        L1 = 0.3 .* A1 .+ 0.2 .* W .+ 0.4 .* randn(rng, n)
        A2 = 0.3 .* L1 .+ 0.2 .* W .+ 0.6 .* randn(rng, n)
        Y = Union{Missing, Float64}[
            0.5 + 0.5 * A2[i] + 0.3 * A1[i] + 0.2 * W[i] + re[i] + 0.3 * randn(rng)
            for i in 1:n
        ]
        Y[1:4] .= missing
        df = DataFrame(; W, A1, L1, A2, Y, cluster_id)

        unclamped = additive_shift_policy(; scale = "raw", lower_q = 0.0, upper_q = 1.0)
        res_seq = run_sequential_lmtp(
            df, [:A1, :A2], :Y;
            baseline = [:W],
            time_vary = [Symbol[], [:L1]],
            delta = 0.3,
            shift = unclamped,
            folds = 3,
            learners = (:glm, :mean),
            weight_truncation = false,
            cluster = :cluster_id,
            fold_groups = fold_grp,
            rng = StableRNG(812),
        )
        @test res_seq.inference_status === :available
        @test res_seq.covariance_kind === :cluster
        @test res_seq.n_clusters == G
        @test res_seq.inference_df == G - 1
        @test res_seq.cluster == cluster_id[5:end]
        expected_se = sqrt(cluster_robust_variance(res_seq.ic; cluster = res_seq.cluster) * G / (G - 1))
        @test res_seq.se ≈ expected_se atol = 1e-12
        tcrit = quantile(TDist(G - 1), 0.975)
        @test res_seq.ci_lower ≈ res_seq.estimate - tcrit * expected_se atol = 1e-12
        @test res_seq.ci_upper ≈ res_seq.estimate + tcrit * expected_se atol = 1e-12

        # Splitting a cluster across fold_groups must throw ArgumentError
        bad_fg = mod1.(1:n, 3)
        @test_throws ArgumentError run_sequential_lmtp(
            dropmissing(df), [:A1, :A2], :Y;
            baseline = [:W],
            time_vary = [Symbol[], [:L1]],
            delta = 0.3,
            shift = unclamped,
            folds = 3,
            learners = (:glm, :mean),
            weight_truncation = false,
            cluster = :cluster_id,
            fold_groups = bad_fg,
            rng = StableRNG(813),
        )

        # Survival LMTP with cluster & fold_groups
        df_surv = DataFrame(
            W = W,
            A1 = [rand(rng) < 0.5 ? "1" : "0" for _ in 1:n],
            A2 = [rand(rng) < 0.5 ? "1" : "0" for _ in 1:n],
            S1 = ones(Float64, n),
            S2 = Float64[rand(rng) < (0.65 + 0.1 * tanh(re[i])) ? 1.0 : 0.0 for i in 1:n],
            cluster_id = cluster_id,
        )
        pol_rec = discrete_recode_policy(Dict("0" => "1"); levels = ["0", "1"])
        res_surv = run_survival_lmtp(
            df_surv, [:A1, :A2], [:S1, :S2];
            baseline = [:W],
            policies = pol_rec,
            folds = 3,
            learners = (:glm, :mean),
            weight_truncation = false,
            cluster = :cluster_id,
            fold_groups = fold_grp,
            rng = StableRNG(814),
        )
        @test res_surv.inference_status === :available
        @test res_surv.covariance_kind === :cluster
        @test res_surv.n_clusters == G
        expected_surv_se = sqrt(cluster_robust_variance(res_surv.ic; cluster = res_surv.cluster) * G / (G - 1))
        @test res_surv.se ≈ expected_surv_se atol = 1e-12
        @test res_surv.interval_scale === :logit
        @test 0.0 < res_surv.ci_lower < res_surv.estimate < res_surv.ci_upper < 1.0
    end

    @testset "PPI ConditionalAcquisition empty numerator, boundary logit CIs, cluster & missing history" begin
        # 1. Empty numerator transitions -> withhold CIs & flag :empty_numerator
        n = 40
        df_empty_num = DataFrame(
            y1 = vcat(zeros(20), ones(20)),
            y2 = Union{Missing, Float64}[i <= 20 ? 0.0 : 1.0 for i in 1:n],
            f1 = fill(0.3, n),
            f2 = fill(0.2, n),
            p1 = ones(n),
            p2 = fill(0.7, n),
        )
        df_empty_num.y2[1:2] .= missing
        spec_empty = LongitudinalPPISpec(;
            outcomes = [:y1, :y2],
            predictions = [:f1, :f2],
            structurally_observed = [1],
            observation = KnownObservation([:p1, :p2]),
            target = ConditionalAcquisition(1, 2),
            provenance = :synthetic,
        )
        fit_empty = run_longitudinal_ppi(df_empty_num, spec_empty; method = :wov)
        @test only(fit_empty.estimate) == 0.0
        @test isnan(only(fit_empty.se))
        @test isnan(only(fit_empty.ci_lower))
        @test isnan(only(fit_empty.ci_upper))
        @test fit_empty.diagnostics.empty_numerator === true
        @test fit_empty.diagnostics.inference_status === :empty_numerator
        for mode in (:covariance, :influence)
            u = CT.CausalDynamics.joint_uncertainty(fit_empty; retain = mode)
            @test u.status === :unavailable
            @test u.covariance === nothing
            @test u.metadata.diagnostics.inference_status === :empty_numerator
        end

        # 2. Linear Wald CI crossing [0, 1] -> boundary_warning + logit-scale CI
        df_cross = DataFrame(
            y1 = zeros(20),
            y2 = Union{Missing, Float64}[i == 1 ? 1.0 : 0.0 for i in 1:20],
            f1 = fill(0.1, 20),
            f2 = fill(0.1, 20),
            p1 = ones(20),
            p2 = fill(0.8, 20),
        )
        df_cross.y2[19:20] .= missing
        spec_cross = LongitudinalPPISpec(;
            outcomes = [:y1, :y2],
            predictions = [:f1, :f2],
            structurally_observed = [1],
            observation = KnownObservation([:p1, :p2]),
            target = ConditionalAcquisition(1, 2),
            provenance = :synthetic,
        )
        fit_cross = run_longitudinal_ppi(df_cross, spec_cross; method = :wov)
        @test 0.0 < only(fit_cross.estimate) < 1.0
        @test fit_cross.diagnostics.boundary_warning !== nothing
        @test fit_cross.diagnostics.interval_scale === :logit
        @test 0.0 < only(fit_cross.ci_lower) < only(fit_cross.estimate) < only(fit_cross.ci_upper) < 1.0

        # 3. Direct _ppi_finish with est > 1.0 -> clamped [0, 1] + @warn + boundary_warning
        base_oob = (estimate = [1.1, 0.5], ic = [0.2 -0.1; -0.2 0.1; 0.1 0.05; -0.1 -0.05])
        # Construct positive denominator so psi = 1.1 / 0.5 = 2.2 > 1.0
        fit_oob = @test_logs (:warn, r"at or outside \(0, 1\)") CT._ppi_finish(
            (target = ConditionalAcquisition(1, 2),),
            :wov,
            base_oob,
            CT._PPIRef[],
            (;);
            level = 0.95,
            correction = :none,
        )
        @test only(fit_oob.estimate) > 1.0
        @test fit_oob.diagnostics.boundary_warning !== nothing
        @test fit_oob.diagnostics.interval_scale === :linear_clipped
        @test 0.0 <= only(fit_oob.ci_lower) <= only(fit_oob.ci_upper) <= 1.0

        # 4. Cluster-robust covariance in run_longitudinal_ppi
        rng = StableRNG(821)
        G_ppi = 20
        m_ppi = 4
        n_ppi = G_ppi * m_ppi
        cl_ppi = repeat(1:G_ppi; inner = m_ppi)
        re_ppi = repeat(0.8 .* randn(rng, G_ppi); inner = m_ppi)
        y1 = re_ppi .+ 0.2 .* randn(rng, n_ppi)
        r2 = rand(rng, n_ppi) .< 0.75
        y2 = ifelse.(r2, re_ppi .+ 0.5 .+ 0.2 .* randn(rng, n_ppi), missing)
        df_cl = DataFrame(
            y1 = y1,
            y2 = y2,
            f1 = 0.7 .* y1,
            f2 = 0.7 .* re_ppi .+ 0.4,
            p1 = ones(n_ppi),
            p2 = fill(0.75, n_ppi),
            cl = cl_ppi,
        )
        spec_cl = LongitudinalPPISpec(;
            outcomes = [:y1, :y2],
            predictions = [:f1, :f2],
            structurally_observed = [1],
            observation = KnownObservation([:p1, :p2]),
            target = VisitMeans(),
            provenance = :synthetic,
        )
        fit_unit = run_longitudinal_ppi(df_cl, spec_cl; method = :va_ppi_f)
        fit_cl = run_longitudinal_ppi(df_cl, spec_cl; method = :va_ppi_f, cluster = :cl)
        @test fit_cl.estimate ≈ fit_unit.estimate
        @test fit_cl.ic ≈ fit_unit.ic
        @test fit_cl.diagnostics.covariance_kind === :cluster
        @test fit_cl.diagnostics.n_clusters == G_ppi
        S_c = reduce(vcat, [sum(fit_cl.ic[cl_ppi .== g, :]; dims = 1) for g in 1:G_ppi])
        @test fit_cl.covariance ≈ (S_c' * S_c) / n_ppi^2 atol = 1e-12
        @test fit_cl.se ≈ sqrt.(diag(fit_cl.covariance)) atol = 1e-12
        @test fit_cl.se[1] > fit_unit.se[1]
        for fit in (fit_unit, fit_cl, run_longitudinal_ppi(df_cl, spec_cl;
                         method = :va_ppi_f, cluster = :cl, correction = :df))
            for mode in (:covariance, :influence)
                u = CT.CausalDynamics.joint_uncertainty(fit; retain = mode)
                @test u.covariance ≈ fit.covariance
                @test u.metadata.context.unit === (fit === fit_unit ? :subject : :cluster)
                if mode === :influence && fit !== fit_unit
                    @test u.ids == unique(cl_ppi)
                end
            end
        end
        # An uncentred sandwich retains the mean term even after a correction
        # leaves a non-zero average influence.
        shifted = deepcopy(fit_cl)
        shifted.ic[:, 1] .+= 0.1
        sums = copy(S_c)
        sums[:, 1] .+= 0.1 * m_ppi
        shifted.covariance .= sums' * sums / n_ppi^2
        shifted.se .= sqrt.(diag(shifted.covariance))
        u = CT.CausalDynamics.joint_uncertainty(shifted; retain = :influence)
        @test u.covariance ≈ shifted.covariance

        # 5. LogisticObservation with missing time-varying history covariates (including shared missingness)
        n_obs_test = 160
        x0 = randn(rng, n_obs_test)
        y1_o = Float64.(rand(rng, n_obs_test) .< 0.4)
        r2_o = rand(rng, n_obs_test) .< (1 ./ (1 .+ exp.(-(-0.2 .+ 0.6 .* x0))))
        y2_o = ifelse.(r2_o, Float64.(rand(rng, n_obs_test) .< 0.5), missing)
        r3_o = rand(rng, n_obs_test) .< (1 ./ (1 .+ exp.(-(0.1 .+ 0.5 .* x0 .+ 0.4 .* r2_o))))
        y3_o = ifelse.(r3_o, Float64.(rand(rng, n_obs_test) .< 0.5), missing)
        # Lagged covariates missing whenever r2_o == false
        lag_cov1 = ifelse.(r2_o, 0.5 .* x0 .+ randn(rng, n_obs_test), missing)
        lag_cov2 = ifelse.(r2_o, -0.3 .* x0 .+ randn(rng, n_obs_test), missing)
        df_miss_hist = DataFrame(
            x0 = x0,
            lag_cov1 = lag_cov1,
            lag_cov2 = lag_cov2,
            y1 = y1_o,
            y2 = y2_o,
            y3 = y3_o,
            f1 = fill(0.4, n_obs_test),
            f2 = fill(0.5, n_obs_test),
            f3 = fill(0.5, n_obs_test),
        )
        obs_miss = LogisticObservation([Symbol[], [:x0], [:x0, :lag_cov1, :lag_cov2]])
        spec_miss = LongitudinalPPISpec(;
            outcomes = [:y1, :y2, :y3],
            predictions = [:f1, :f2, :f3],
            structurally_observed = [1],
            observation = obs_miss,
            target = VisitMeans(),
            provenance = :synthetic,
        )
        fit_miss = run_longitudinal_ppi(df_miss_hist, spec_miss; method = :va_ppi_f)
        @test all(isfinite, fit_miss.estimate)
        @test all(isfinite, fit_miss.se) && all(>(0), fit_miss.se)
        @test 0.0 < fit_miss.diagnostics.probability_ranges[3][1] <
              fit_miss.diagnostics.probability_ranges[3][2] < 1.0
    end

    @testset "Sensitivity partial_r2_calibration cluster df & bias_to_null" begin
        cal_row = partial_r2_calibration(0.8, 0.2; r2_du = 0.05, r2_yu = 0.05, n = 400, df_adjust = 1)
        cal_cl = partial_r2_calibration(0.8, 0.2; r2_du = 0.05, r2_yu = 0.05, n = 400, df_adjust = 1, n_clusters = 20)
        cal_df = partial_r2_calibration(0.8, 0.2; r2_du = 0.05, r2_yu = 0.05, n = 400, df = 18)
        @test cal_cl.df == 18.0
        @test cal_df.df == 18.0
        @test cal_cl.bias ≈ cal_df.bias atol = 1e-12
        @test abs(cal_cl.bias) < abs(cal_row.bias)
        @test cal_row.df == 398.0

        @test CT.bias_to_null(0.8, 0.2) == tipping_point_bias(0.8, 0.2)
        @test CT.bias_to_null(-0.8, 0.2; alpha = 0.10) == tipping_point_bias(-0.8, 0.2; alpha = 0.10)
        @test CT.bias_to_null(0.1, 0.2) == tipping_point_bias(0.1, 0.2)
    end

    @testset "Partial interference propensity_diagnostics & handle_missing" begin
        rng = StableRNG(831)
        K = 60
        n_k = 6
        n = K * n_k
        cluster = repeat(1:K; inner = n_k)
        X = randn(rng, n)
        p_a = 1.0 ./ (1.0 .+ exp.(-(0.5 .* X)))
        A = Int.(rand(rng, n) .< p_a)
        Y_full = Vector{Float64}(undef, n)
        for k in 1:K
            rows = ((k - 1) * n_k + 1):(k * n_k)
            sum_a = sum(A[rows])
            for i in rows
                a_other = (sum_a - A[i]) / (n_k - 1)
                Y_full[i] = 1.0 + 1.5 * A[i] + 1.0 * a_other + 1.2 * X[i] + 0.4 * randn(rng)
            end
        end

        # 1. Complete data propensity_diagnostics
        df_full = DataFrame(cluster = cluster, X = X, A = A, Y = Y_full)
        res_full = run_partial_interference(
            df_full, :Y, :A, [:X];
            cluster = :cluster, allocation_probs = (0.3, 0.7),
        )
        pd = res_full.propensity_diagnostics
        @test pd.min_propensity ≈ minimum(res_full.propensity)
        @test pd.max_propensity ≈ maximum(res_full.propensity)
        @test 0.0 < pd.min_propensity < pd.max_propensity < 1.0
        @test pd.cluster_ess > 2.0
        @test 0.0 < pd.max_weight_share < 0.5
        @test pd.positivity_ok === true

        # 2. Extreme imbalanced clusters flag positivity_ok == false
        a_ext = vcat(zeros(Int, 100), ones(Int, 100), [0, 1])
        df_ext = DataFrame(
            A = a_ext,
            Y = 1.0 .+ 2.0 .* a_ext,
            cluster = vcat(fill(1, 100), fill(2, 100), [3, 3]),
        )
        res_ext = run_partial_interference(
            df_ext, :Y, :A;
            cluster = :cluster, allocation_probs = (0.05, 0.95),
        )
        @test res_ext.propensity_diagnostics.positivity_ok === false

        # 3. MAR outcome missingness: :drop vs :ipcw
        p_obs = 1.0 ./ (1.0 .+ exp.(-(0.8 .- 1.2 .* X .- 0.6 .* A)))
        R_obs = rand(rng, n) .< p_obs
        df_miss = DataFrame(
            cluster = cluster,
            X = X,
            A = A,
            Y = ifelse.(R_obs, Y_full, missing),
        )
        res_drop = run_partial_interference(
            df_miss, :Y, :A, [:X];
            cluster = :cluster, allocation_probs = (0.3, 0.7), handle_missing = :drop,
        )
        res_ipcw = run_partial_interference(
            df_miss, :Y, :A, [:X];
            cluster = :cluster, allocation_probs = (0.3, 0.7), handle_missing = :ipcw,
        )
        @test res_drop.handle_missing === :drop
        @test res_ipcw.handle_missing === :ipcw
        @test res_drop.n_obs == count(R_obs)
        @test res_ipcw.n_obs == count(R_obs)
        @test res_ipcw.n_rows == n
        @test isfinite(res_drop.overall.estimate)
        @test isfinite(res_ipcw.overall.estimate)
        @test abs(res_ipcw.means.mu_alpha0.estimate - res_full.means.mu_alpha0.estimate) <
              abs(res_drop.means.mu_alpha0.estimate - res_full.means.mu_alpha0.estimate) + 0.15
    end
end

end
