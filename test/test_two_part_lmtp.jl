using CausalTargeted
using DataFrames
using Distributions
using Random
using StableRNGs
using Statistics
using Test

@testset "two-part discrete LMTP" begin
    rng = StableRNG(11)
    n = 500
    arms = ["R", "SS", "SC"]
    A = rand(rng, arms, n)
    W = randn(rng, n)
    p_pres = [a == "SS" ? 0.65 : a == "SC" ? 0.45 : 0.30 for a in A]
    pres = [rand(rng, Bernoulli(p)) for p in p_pres]
    shift = [a == "SS" ? 1.2 : a == "SC" ? 0.4 : 0.0 for a in A]
    intensity = [
        p ? max(0.1, 0.5 + 0.3 * W[i] + shift[i] + 0.2 * randn(rng)) : 0.0
        for (i, p) in enumerate(pres)
    ]
    df = DataFrame(A = A, W = W, Y_pres = Float64.(pres), Y_int = intensity)

    @testset "arm contrast" begin
        res = run_two_part_discrete_lmtp_contrast(
            df, :A;
            presence = :Y_pres,
            intensity = :Y_int,
            arm_hi = "SS",
            arm_ref = "R",
            levels = arms,
            baseline = [:W],
            folds = 3,
            learners_outcome = (:glm, :mean),
            weight_truncation = false,
            rng = StableRNG(12),
        )
        @test isfinite(res.presence.estimate)
        @test isfinite(res.presence.se)
        @test res.presence.n == n
        @test isfinite(res.intensity.estimate)
        @test isfinite(res.intensity.se)
        @test res.presence.se ≈ std(res.presence.hi.ic .- res.presence.ref.ic) / sqrt(n)
        @test res.intensity.se ≈ std(res.intensity.hi.ic .- res.intensity.ref.ic) /
            sqrt(res.intensity.n)
        @test res.intensity.n == count(>(0), df.Y_pres)
        @test res.intensity.conditional_on === :Y_pres
        @test res.contrast == "SS_vs_R"
    end

    @testset "vector clusters follow positive-intensity rows" begin
        cluster_ids = repeat(1:div(n, 5); inner = 5)
        df_missing = copy(df)
        df_missing.Y_pres = Union{Missing, Float64}[value for value in df.Y_pres]
        df_missing.Y_pres[1:8] .= missing
        result = run_two_part_discrete_lmtp_contrast(
            df_missing, :A;
            presence = :Y_pres, intensity = :Y_int,
            arm_hi = "SS", arm_ref = "R", levels = arms,
            baseline = [:W], folds = 2, learners_outcome = (:glm, :mean),
            cluster = cluster_ids, handle_missing = :drop, rng = StableRNG(19),
        )
        @test result.presence.hi.covariance_kind == :cluster
        @test result.intensity.hi.covariance_kind == :cluster
        @test length(result.intensity.hi.cluster) == result.intensity.n
    end

    @testset "single policy + execute_estimand" begin
        policy = discrete_static_policy("SS"; levels = arms)
        single = run_two_part_discrete_lmtp(
            df, :A;
            presence = :Y_pres,
            intensity = :Y_int,
            policy = policy,
            baseline = [:W],
            folds = 3,
            learners_outcome = (:glm, :mean),
            rng = StableRNG(13),
        )
        @test isfinite(single.presence.estimate)
        @test isfinite(single.intensity.estimate)
        @test single.n_intensity == count(>(0), df.Y_pres)

        estimand = TwoPartInterventionalMean(:A, :Y_pres, :Y_int, [:W], policy)
        @test estimand_engine(estimand) === :two_part_discrete_lmtp
        grid = execute_estimand(estimand, df; folds = 2, rng = StableRNG(14), metadata = false)
        @test nrow(grid) == 2
        @test all(isfinite, grid.est)
    end

    @testset "synthetic recovery (#35 DGP)" begin
        rng = StableRNG(7)
        df = DataFrame(
            id = repeat(1:100; inner = 3),
            arm = rand(rng, ["R", "SS"], 300),
        )
        logit_p = @. -1.0 + (df.arm == "SS") * 0.6
        p = 1.0 ./ (1.0 .+ exp.(-logit_p))
        df.y = zeros(300)
        for i in 1:300
            if rand(rng) < p[i]
                df.y[i] = exp(randn(rng) * 0.5 + (df.arm[i] == "SS") * 0.4)
            end
        end
        df.y_bin = Float64.(df.y .> 0)
        df.y_log = [y > 0 ? log(y) : missing for y in df.y]

        res = run_two_part_discrete_lmtp_contrast(
            df, :arm;
            presence = :y_bin,
            intensity = :y_log,
            arm_hi = "SS",
            arm_ref = "R",
            levels = ["R", "SS"],
            baseline = Symbol[],
            cluster = :id,
            folds = 3,
            learners_outcome = (:glm, :mean),
            rng = StableRNG(8),
        )
        @test res.presence.estimate > 0.05
        @test res.intensity.estimate > 0.05
        @test res.presence.hi.covariance_kind == :cluster
    end

    @testset "empty positive-only hurdle sample (issue #50)" begin
        probe = DataFrame(
            arm = repeat(["R", "SS"], inner = 6),
            presence = zeros(12),
            intensity = fill(missing, 12),
        )
        r = run_two_part_discrete_lmtp_contrast(
            probe, :arm;
            presence = :presence,
            intensity = :intensity,
            arm_hi = "SS",
            arm_ref = "R",
            levels = ["R", "SS"],
            learners_outcome = (:glm, :mean),
            folds = 2,
            rng = StableRNG(50),
        )
        @test r.presence.n == 12
        @test isfinite(r.presence.estimate)
        @test r.intensity.n == 0
        @test isnan(r.intensity.estimate)
        @test isnan(r.intensity.se)
        @test isnan(r.intensity.lower)
        @test isnan(r.intensity.upper)
        @test r.intensity.inference_status === :empty_sample
        @test !r.intensity.hi.positivity.ok
        @test !r.intensity.ref.positivity.ok

        single = run_two_part_discrete_lmtp(
            probe, :arm;
            presence = :presence,
            intensity = :intensity,
            policy = DiscreteTreatmentPolicy(; levels = ["R", "SS"], static = "SS"),
            learners_outcome = (:glm, :mean),
            folds = 2,
            rng = StableRNG(51),
        )
        @test single.n_intensity == 0
        @test isnan(single.intensity.estimate)
        @test isnan(single.intensity.se)
        @test single.intensity.inference_status === :empty_sample
        @test !single.intensity.positivity.ok

        boot = bootstrap_two_part_discrete_lmtp_contrast(
            probe, :arm;
            presence = :presence,
            intensity = :intensity,
            arm_hi = "SS",
            arm_ref = "R",
            levels = ["R", "SS"],
            B = 5,
            folds = 2,
            learners_outcome = (:glm, :mean),
            rng = StableRNG(52),
        )
        @test boot.intensity.n_success == 0
        @test isnan(boot.intensity.se)
        @test isnan(boot.intensity.lower)
        @test isnan(boot.intensity.upper)
    end

    @testset "one arm with no positive observations (issue #50)" begin
        probe_one_arm = DataFrame(
            arm = repeat(["R", "SS"], inner = 6),
            presence = vcat(zeros(6), ones(6)),
            intensity = vcat(fill(missing, 6), [1.1, 1.4, 1.2, 1.6, 1.3, 1.5]),
        )
        r = run_two_part_discrete_lmtp_contrast(
            probe_one_arm, :arm;
            presence = :presence,
            intensity = :intensity,
            arm_hi = "SS",
            arm_ref = "R",
            levels = ["R", "SS"],
            learners_outcome = (:glm, :mean),
            folds = 2,
            rng = StableRNG(53),
        )
        @test r.presence.n == 12
        @test isfinite(r.presence.estimate)
        @test r.intensity.n == 6
        @test r.intensity.inference_status !== :trivial
        @test !r.intensity.ref.positivity.ok
        @test isnan(r.intensity.se)
    end

    @testset "IPCW analytic inference & empty-baseline fast path (issue #53)" begin
        rng53 = StableRNG(5301)
        n53 = 240
        clusters53 = repeat(1:48; inner = 5)
        arms53 = rand(rng53, ["R", "SS", "SC"], n53)
        w53 = randn(rng53, n53)
        p_pres53 = [
            1.0 / (1.0 + exp(-(-0.4 + 0.9 * (arms53[i] == "SS") + 0.3 * (arms53[i] == "SC") + 0.4 * w53[i])))
            for i in 1:n53
        ]
        pres_obs = Float64.(rand(rng53, n53) .< p_pres53)
        # Differential MAR missingness on presence and positive intensity
        p_r_pres = [
            1.0 / (1.0 + exp(-(0.5 + 0.7 * (arms53[i] == "SS") - 0.5 * w53[i])))
            for i in 1:n53
        ]
        r_pres = rand(rng53, n53) .< p_r_pres
        pres_col = Union{Missing, Float64}[r_pres[i] ? pres_obs[i] : missing for i in 1:n53]
        int_col = Vector{Union{Missing, Float64}}(undef, n53)
        for i in 1:n53
            if !ismissing(pres_col[i]) && pres_col[i] > 0 && rand(rng53) < 0.85
                int_col[i] = 1.0 + 0.7 * (arms53[i] == "SS") + 0.3 * w53[i] + 0.25 * randn(rng53)
            else
                int_col[i] = missing
            end
        end
        df53 = DataFrame(
            arm = arms53,
            W = w53,
            cluster = clusters53,
            Y_pres = pres_col,
            Y_int = int_col,
        )

        # Adjusted covariate IPCW contrast: unit and cluster-robust
        unit_cov = run_two_part_discrete_lmtp_contrast(
            df53, :arm;
            presence = :Y_pres,
            intensity = :Y_int,
            arm_hi = "SS",
            arm_ref = "R",
            levels = ["R", "SS", "SC"],
            baseline = [:W],
            folds = 3,
            learners_outcome = (:glm, :mean),
            handle_missing = :ipcw,
            weight_truncation = false,
            rng = StableRNG(5302),
        )
        for part in (unit_cov.presence, unit_cov.intensity)
            @test part.inference_status === :available
            @test isfinite(part.estimate)
            @test isfinite(part.se) && part.se > 0
            @test part.lower < part.estimate < part.upper
            @test all(isfinite, part.hi.ic) && all(isfinite, part.ref.ic)
            @test part.se ≈ std(part.hi.ic .- part.ref.ic) / sqrt(length(part.hi.ic))
        end

        clust_cov = run_two_part_discrete_lmtp_contrast(
            df53, :arm;
            presence = :Y_pres,
            intensity = :Y_int,
            arm_hi = "SS",
            arm_ref = "R",
            levels = ["R", "SS", "SC"],
            baseline = [:W],
            folds = 3,
            learners_outcome = (:glm, :mean),
            handle_missing = :ipcw,
            weight_truncation = false,
            cluster = :cluster,
            rng = StableRNG(5303),
        )
        for part in (clust_cov.presence, clust_cov.intensity)
            @test part.inference_status === :available
            @test part.hi.covariance_kind === :cluster
            @test isfinite(part.estimate)
            @test isfinite(part.se) && part.se > 0
            @test part.lower < part.estimate < part.upper
            expected_se = CausalTargeted._discrete_influence_interval(
                part.estimate, part.hi.ic .- part.ref.ic; cluster = part.hi.cluster,
            ).se
            @test part.se ≈ expected_se
        end

        # Empty-baseline fast path under MAR-given-arm: matches arm-stratified means
        rng_mar = StableRNG(5304)
        n_mar = 150
        cl_mar = repeat(1:30; inner = 5)
        arm_mar = vcat(fill("R", 60), fill("SS", 15), fill("SC", 75))
        Random.shuffle!(rng_mar, arm_mar)
        # Extreme/fragile presence rates across arms (SS all 1 except 1 zero; R low)
        pres_mar = Float64[
            arm_mar[i] == "SS" ? 1.0 : (arm_mar[i] == "SC" ? Float64(rand(rng_mar) < 0.4) : Float64(rand(rng_mar) < 0.25))
            for i in 1:n_mar
        ]
        p_obs_arm = [arm_mar[i] == "SS" ? 0.55 : (arm_mar[i] == "SC" ? 0.75 : 0.90) for i in 1:n_mar]
        r_mar = rand(rng_mar, n_mar) .< p_obs_arm
        pres_miss = Union{Missing, Float64}[r_mar[i] ? pres_mar[i] : missing for i in 1:n_mar]
        int_miss = Union{Missing, Float64}[
            (!ismissing(pres_miss[i]) && pres_miss[i] > 0 && rand(rng_mar) < (arm_mar[i] == "SS" ? 0.6 : 0.85)) ?
                (1.5 + 0.8 * (arm_mar[i] == "SS") + 0.3 * randn(rng_mar)) : missing
            for i in 1:n_mar
        ]
        df_mar = DataFrame(arm = arm_mar, cluster = cl_mar, pres = pres_miss, int = int_miss)

        fast_unit = run_two_part_discrete_lmtp_contrast(
            df_mar, :arm;
            presence = :pres,
            intensity = :int,
            arm_hi = "SS",
            arm_ref = "R",
            levels = ["R", "SS", "SC"],
            baseline = Symbol[],
            folds = 3,
            handle_missing = :ipcw,
            weight_truncation = false,
            rng = StableRNG(5305),
        )
        obs_pres_hi = collect(Float64, skipmissing(df_mar.pres[df_mar.arm .== "SS"]))
        obs_pres_ref = collect(Float64, skipmissing(df_mar.pres[df_mar.arm .== "R"]))
        @test fast_unit.presence.inference_status === :available
        @test fast_unit.presence.estimate ≈ mean(obs_pres_hi) - mean(obs_pres_ref)
        @test isfinite(fast_unit.presence.se) && fast_unit.presence.se > 0
        @test fast_unit.presence.lower < fast_unit.presence.estimate < fast_unit.presence.upper

        int_rows = df_mar[.!ismissing.(df_mar.pres) .& (coalesce.(df_mar.pres, 0) .> 0), :]
        obs_int_hi = collect(Float64, skipmissing(int_rows.int[int_rows.arm .== "SS"]))
        obs_int_ref = collect(Float64, skipmissing(int_rows.int[int_rows.arm .== "R"]))
        @test fast_unit.intensity.inference_status === :available
        @test fast_unit.intensity.estimate ≈ mean(obs_int_hi) - mean(obs_int_ref)
        @test isfinite(fast_unit.intensity.se) && fast_unit.intensity.se > 0
        expected_int_var = ((length(obs_int_hi) - 1) / length(obs_int_hi)) * var(obs_int_hi) / length(obs_int_hi) +
            ((length(obs_int_ref) - 1) / length(obs_int_ref)) * var(obs_int_ref) / length(obs_int_ref)
        @test fast_unit.intensity.se^2 ≈ expected_int_var * (nrow(int_rows) / (nrow(int_rows) - 1))

        # Check nuisance_fit_counts == (0, 0) directly on discrete contrast fast path
        fast_disc = run_discrete_lmtp_contrast(
            df_mar, :arm, :pres;
            arm_hi = "SS", arm_ref = "R", levels = ["R", "SS", "SC"],
            baseline = Symbol[], folds = 3, handle_missing = :ipcw,
            family_outcome = :binomial, weight_truncation = false,
            cluster = :cluster, rng = StableRNG(5306),
        )
        @test fast_disc.nuisance_fit_counts == (outcome_model_fits = 0, treatment_model_fits = 0)
        @test fast_disc.inference_status === :available
        @test fast_disc.covariance_kind === :cluster
        @test fast_disc.estimate ≈ mean(obs_pres_hi) - mean(obs_pres_ref)
        @test isfinite(fast_disc.se) && fast_disc.se > 0

        fast_clust = run_two_part_discrete_lmtp_contrast(
            df_mar, :arm;
            presence = :pres, intensity = :int,
            arm_hi = "SS", arm_ref = "R", levels = ["R", "SS", "SC"],
            baseline = Symbol[], folds = 3, handle_missing = :ipcw,
            weight_truncation = false, cluster = :cluster, rng = StableRNG(5307),
        )
        for part in (fast_clust.presence, fast_clust.intensity)
            @test part.inference_status === :available
            @test part.hi.covariance_kind === :cluster
            @test isfinite(part.se) && part.se > 0
            @test part.lower < part.estimate < part.upper
        end

        # Empty-baseline :drop on binomial presence also avoids NNloglik instability
        fast_drop_bin = run_discrete_lmtp_contrast(
            df_mar, :arm, :pres;
            arm_hi = "SS", arm_ref = "R", levels = ["R", "SS", "SC"],
            baseline = Symbol[], folds = 3, handle_missing = :drop,
            family_outcome = :binomial, weight_truncation = false,
            rng = StableRNG(5308),
        )
        @test fast_drop_bin.nuisance_fit_counts == (outcome_model_fits = 0, treatment_model_fits = 0)
        @test fast_drop_bin.inference_status === :available
        @test fast_drop_bin.estimate ≈ mean(obs_pres_hi) - mean(obs_pres_ref)

        # Positivity violation when an arm has zero observed outcomes under :ipcw
        df_missing_arm = copy(df_mar)
        df_missing_arm.pres[df_missing_arm.arm .== "SS"] .= missing
        pos_fail = run_discrete_lmtp_contrast(
            df_missing_arm, :arm, :pres;
            arm_hi = "SS", arm_ref = "R", levels = ["R", "SS", "SC"],
            baseline = Symbol[], folds = 3, handle_missing = :ipcw,
            family_outcome = :binomial, weight_truncation = false,
            rng = StableRNG(5309),
        )
        @test pos_fail.inference_status === :positivity_violation
        @test !pos_fail.positivity.ok
        @test isnan(pos_fail.se) && isnan(pos_fail.lower) && isnan(pos_fail.upper)
    end
end
