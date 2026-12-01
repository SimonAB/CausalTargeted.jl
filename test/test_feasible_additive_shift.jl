using Distributions: Normal, pdf

@testset "Feasible additive shifts" begin
    policy = feasible_additive_shift_policy(-2.0, 2.0; sd_scale = 0.5)
    a = [-3.0, -2.0, -1.5, 0.0, 1.5, 2.0, 3.0]
    @test apply_policy_values(a, 2, policy) == [-3.0, -1.0, -0.5, 1.0, 1.5, 2.0, 3.0]
    @test apply_policy_values(a, -2, policy) == [-3.0, -2.0, -1.5, -1.0, 0.5, 1.0, 3.0]
    @test apply_policy_values(a, 0, policy) == a
    @test apply_policy_values(a, 12, policy) == a
    @test apply_policy_values([1.0, 1.0], 2, policy; stratum_mask = [true, false]) == [2.0, 1.0]
    @test_throws ArgumentError feasible_additive_shift_policy(0, 1; sd_scale = 0)
    @test_throws ArgumentError feasible_additive_shift_policy(0, 1; sd_scale = -1)
    @test_throws ArgumentError feasible_additive_shift_policy(1, 1; sd_scale = 1)
    @test_throws ArgumentError feasible_additive_shift_policy(2, 1; sd_scale = 1)
    @test_throws ArgumentError feasible_additive_shift_policy(-Inf, 1; sd_scale = 1)

    ratio(a, step, mask = nothing; weight_truncation = false) =
        CausalTargeted._feasible_gaussian_ratio(
            a, zeros(length(a)), 1.0, policy, step, mask;
            weight_truncation = weight_truncation,
        )
    law = Normal()
    @test ratio([-1.5, 0.0, 1.5, 3.0], 1.0) ≈ [0.0, pdf(law, -1) / pdf(law, 0), 1 + exp(1), 1.0]
    @test ratio([1.5, 0.0, -1.5, -3.0], -1.0) ≈ [0.0, pdf(law, 1) / pdf(law, 0), 1 + exp(1), 1.0]
    @test ratio(a, 0.0) == ones(length(a))
    @test ratio([1.5, 1.5], 1.0, [true, false]) ≈ [1 + exp(1), 1.0]
    # Extreme tail ratio: uncapped throws DomainError on Float64 overflow/underflow,
    # whereas the truncated path remains finite for downstream weight capping.
    @test_throws DomainError CausalTargeted._feasible_gaussian_ratio(
        [0.0], [100.0], 0.1, policy, 1.0, nothing; weight_truncation = false,
    )
    @test all(isfinite, CausalTargeted._feasible_gaussian_ratio(
        [0.0], [100.0], 0.1, policy, 1.0, nothing; weight_truncation = true,
    ))
    grid = collect(-7.9995:0.001:7.9995)
    for step in [-1.0, 1.0]
        @test sum(pdf.(law, grid) .* ratio(grid, step)) * 0.001 ≈ 1 atol = 1e-7
    end

    # With supplied nuisance predictions, compare the point estimate and EIF
    # to the scalar weighted-intercept update and the observed-mean contrast.
    y = [2.0, 4.0, 7.0, 9.0]
    q = [2.0, 3.0, 5.0, 8.0]
    q_shifted = [3.0, 5.0, 5.0, 8.0]
    weights = ratio([-1.5, 0.0, 1.5, 3.0], 1.0)
    components = (; y, Q_obs = q, Q1 = q_shifted, Q0 = q,
        H1 = weights, H0 = ones(4), n = 4, trunc = Inf, family_outcome = :negbin,
        inference_status = :available)
    fit = lmtp_tmle_from_components(components; estimator = :tmle, epochs = 1)
    multiplier = sum(weights .* y) / sum(weights .* q)
    estimate = mean(multiplier .* q_shifted) - mean(y)
    contribution = weights .* (y .- multiplier .* q) .+ multiplier .* q_shifted .- y
    @test fit.estimate ≈ estimate
    @test fit.ic ≈ contribution .- estimate
    @test fit.se ≈ std(contribution) / sqrt(length(y))

    rng = StableRNG(47)
    exposure = randn(rng, 120)
    data = DataFrame(A = exposure, Y = exposure .+ randn(rng, length(exposure)))
    for cache in (true, false)
        grid = run_lmtp_grid(data, :A, :Y; baseline = Symbol[], policy,
            deltas = [-2.0, 0.0, 2.0], learners_outcome = (:glm,), learners_trt = (:glm,),
            stratify_by = nothing, cache_nuisances = cache, weight_truncation = false,
            simultaneous = false, parallel = false)
        @test grid.inference_status == [:available, :trivial, :available]
        @test grid.effective_shift ≈ [mean(apply_policy_values(exposure, d, policy) .- exposure)
            for d in grid.delta]
        @test all(isfinite, grid.se)
    end

    # Default weight_truncation = true withholds CIs and reports :truncated_weights.
    trunc_grid = run_lmtp_grid(data, :A, :Y; baseline = Symbol[], policy,
        deltas = [-2.0, 0.0, 2.0], learners_outcome = (:glm,), learners_trt = (:glm,),
        stratify_by = nothing, weight_truncation = true,
        simultaneous = false, parallel = false)
    @test trunc_grid.inference_status == [:truncated_weights, :trivial, :truncated_weights]
    @test all(isnan, trunc_grid.se[[1, 3]])
    @test trunc_grid.se[2] == 0.0

    # Oversized shift (|delta * sd_scale| > U - L) is algebraically the identity policy.
    oversized = run_lmtp_grid(data, :A, :Y; baseline = Symbol[], policy,
        deltas = [12.0], learners_outcome = (:glm,), learners_trt = (:glm,),
        stratify_by = nothing, weight_truncation = false,
        simultaneous = false, parallel = false)
    @test only(oversized.inference_status) === :trivial
    @test only(oversized.est) == 0.0
    @test only(oversized.shift_retention) == 0.0

    # Stratified feasible additive shift grid.
    data_strat = copy(data)
    data_strat.group = repeat(["g1", "g2"], inner = length(exposure) ÷ 2)
    strat_grid = run_lmtp_grid(data_strat, :A, :Y; baseline = Symbol[], policy,
        deltas = [0.0, 2.0], learners_outcome = (:glm,), learners_trt = (:glm,),
        stratify_by = :group, weight_truncation = false,
        simultaneous = false, parallel = false)
    @test nrow(strat_grid) == 4
    nonzero_strat = strat_grid[strat_grid.delta .== 2.0, :]
    @test all(nonzero_strat.inference_status .== :available)
    @test all(isfinite, nonzero_strat.se)

    # Configuration error guards.
    @test_throws ArgumentError run_lmtp_grid(data, :A, :Y; baseline = Symbol[], policy,
        deltas = [2.0], density_ratio = :classification,
        stratify_by = nothing, simultaneous = false, parallel = false)
    @test_throws ArgumentError run_lmtp_grid(data, :A, :Y; baseline = Symbol[], policy,
        deltas = [2.0], positivity = true,
        stratify_by = nothing, simultaneous = false, parallel = false)
end

@testset "Feasible additive shift screening" begin
    policy = feasible_additive_shift_policy(0.0, 4.0; sd_scale = 0.5)
    data = DataFrame(A = [1.0, 1.5, 2.5, 3.0])
    deltas = [4.0, -4.0, 0.0, 1.0, -1.0, 2.0, -2.0]
    screen(data, policy, deltas; min_fraction_shifted, min_relative_ess) =
        screen_feasible_additive_shifts(data, :A; baseline = Symbol[], policy, deltas,
            min_fraction_shifted, min_relative_ess, folds = 2, learners_trt = (:mean,))

    report = screen(data, policy, deltas; min_fraction_shifted = 0.5, min_relative_ess = 0.0)
    @test report.delta == deltas
    @test report.effective_shift == [1.0, -1.0, 0.0, 0.5, -0.5, 1.0, -1.0]
    @test report.fraction_shifted == [0.5, 0.5, 0.0, 1.0, 1.0, 1.0, 1.0]
    @test report.eligible == [true, true, false, true, true, true, true]
    @test report.delta[report.selected] == [2.0, -2.0]
    @test metadata(report, "direction_status") == (increase = :selected, decrease = :selected)
    @test report.ess[3] == nrow(data)
    @test report.relative_ess[3] == 1.0

    cutoff = first(report.relative_ess)
    at_cutoff = screen(data, policy, [4.0]; min_fraction_shifted = 0.5, min_relative_ess = cutoff)
    @test only(at_cutoff.eligible) && only(at_cutoff.selected)
    @test metadata(at_cutoff, "direction_status") ==
        (increase = :selected, decrease = :no_eligible_candidate)
    above_cutoff = screen(data, policy, [4.0];
        min_fraction_shifted = 0.5, min_relative_ess = nextfloat(cutoff))
    @test !only(above_cutoff.eligible) && !only(above_cutoff.selected)
    @test metadata(above_cutoff, "direction_status") ==
        (increase = :no_eligible_candidate, decrease = :no_eligible_candidate)
    zero = screen(data, policy, [0.0]; min_fraction_shifted = 0.0, min_relative_ess = 1.0)
    @test only(zero.eligible) && !only(zero.selected)

    # Unequal fold sizes and covariate-dependent means exercise pooling at observed A and W.
    data = DataFrame(A = [-2.5, -1.75, -0.75, 0.0, 0.75, 1.75, 2.5],
        W = [-1.0, 1.0, -0.5, 0.25, 0.5, -1.0, 1.0])
    policy = feasible_additive_shift_policy(-2.0, 2.0; sd_scale = 0.5)
    report = screen_feasible_additive_shifts(data, :A; baseline = [:W], policy,
        deltas = [-2.0, 2.0], min_fraction_shifted = 0.0, min_relative_ess = 0.0,
        folds = 3, learners_trt = (:glm,), rng = StableRNG(71))
    estimation_data = DataFrames.transform(data, :A => copy => :Y)
    cache = build_lmtp_fold_cache(estimation_data, :A, :Y, [:W], 3, StableRNG(71);
        learners_outcome = (:mean,), learners_trt = (:glm,), weight_truncation = false)
    for row in eachrow(report)
        shifted = apply_policy_values(data.A, row.delta, policy)
        components = lmtp_components_from_cache(cache, shifted, data.A;
            policy, policy_delta = row.delta, weight_truncation = false)
        weights = components.H1
        @test any(iszero, weights)
        @test maximum(weights) > 1.0
        @test row.ess ≈ sum(weights)^2 / sum(abs2, weights)
        @test row.relative_ess ≈ row.ess / nrow(data)
    end

    # Undefined ESS for all-zero weights and unrepresentable uncapped ratios.
    data = DataFrame(A = fill(0.125, 4))
    policy = feasible_additive_shift_policy(0.0, 1.0; sd_scale = 1.0)
    report = screen(data, policy, [0.25, 0.0625, 0.0];
        min_fraction_shifted = 0.0, min_relative_ess = 0.0)
    @test all(isnan, report.ess[1:2])
    @test report.eligible == [false, false, true]
    @test report.ess[3] == nrow(data)
    @test !any(report.selected)

    # Reject boolean exposures and missing baseline columns up front.
    bool_data = DataFrame(A = [true, false, true, false], W = [0.0, 1.0, 0.0, 1.0])
    @test_throws ArgumentError screen_feasible_additive_shifts(
        bool_data, :A; baseline = [:W], policy, deltas = [0.5],
        min_fraction_shifted = 0.0, min_relative_ess = 0.0, folds = 2, learners_trt = (:mean,),
    )
    @test_throws ArgumentError screen_feasible_additive_shifts(
        data, :A; baseline = [:missing_col], policy, deltas = [0.5],
        min_fraction_shifted = 0.0, min_relative_ess = 0.0, folds = 2, learners_trt = (:mean,),
    )
end
