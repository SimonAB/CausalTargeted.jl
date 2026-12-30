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

    invalid = screen_feasible_additive_shifts(data, :A; baseline = Symbol[], policy,
        deltas = report.delta,
        folds = 2, learners_trt = (:mean,), loss_components = (:magnitude, :dispersion))
    @test invalid.eligible == [false, false, true]
    @test all(isnan, invalid.selection_loss)
    @test all(isnan, invalid.loss_magnitude) && all(isnan, invalid.loss_dispersion)
    @test !any(invalid.selected)
    @test metadata(invalid, "loss_weights") == (increase = nothing, decrease = nothing)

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

@testset "Magnitude-only screening matches CausalTargeted v0.9.12" begin
    data = DataFrame(A = [1.0, 1.5, 2.5, 3.0])
    policy = feasible_additive_shift_policy(0.0, 4.0; sd_scale = 0.5)
    grid = [4.0, -4.0, 0.0, 1.0, -1.0, 2.0, -2.0, 2.0]
    screen_grid(deltas; kwargs...) = screen_feasible_additive_shifts(
        data, :A; baseline = Symbol[], policy, deltas, folds = 2, learners_trt = (:mean,),
        min_fraction_shifted = 0.5, min_relative_ess = 0.0, rng = StableRNG(42), kwargs...,
    )

    # Reference output from v0.9.12 with this grid, including both kinds of tie.
    published_ess = [1.001415957082466, 1.001415957082466, 4.0, 1.3158842628284482,
        1.3158842628284484, 1.0524946133592754, 1.052494613359275, 1.0524946133592754]
    original = screen_grid(grid)
    @test propertynames(original) ==
        [:delta, :effective_shift, :fraction_shifted, :ess, :relative_ess, :eligible, :selected]
    @test eltype.(eachcol(original)) == [Float64, Float64, Float64, Float64, Float64, Bool, Bool]
    @test original.delta == grid
    @test original.effective_shift == [1.0, -1.0, 0.0, 0.5, -0.5, 1.0, -1.0, 1.0]
    @test original.fraction_shifted == [0.5, 0.5, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    @test original.ess ≈ published_ess rtol = 1e-12
    @test original.relative_ess ≈ published_ess ./ nrow(data) rtol = 1e-12
    @test original.eligible == [true, true, false, true, true, true, true, true]
    @test original.selected == [false, false, false, false, false, true, true, false]
    @test metadata(original; style = true) == Dict(
        "direction_status" => ((increase = :selected, decrease = :selected), :note),
    )

    explicit = (loss_components = (:magnitude,), method = :adaptive_normalisation)
    for deltas in (grid, [0.0, 20.0], [4.0, 1.0, 2.0], [1.0, 1.0 + 1e-10])
        default = screen_grid(deltas)
        specified = screen_grid(deltas; explicit...)
        @test isequal(default, specified)
        @test metadata(default; style = true) == metadata(specified; style = true)
    end
    # A tiny but real gain in magnitude must not be discarded as a constant loss.
    @test screen_grid([1.0, 1.0 + 1e-10]).selected == [false, true]
end

@testset "Adaptive normalisation of feasible shift losses" begin
    data = DataFrame(A = [1.0, 1.5, 2.5, 3.0])
    policy = feasible_additive_shift_policy(0.0, 4.0; sd_scale = 0.5)
    grid = [4.0, -4.0, 0.0, 1.0, -1.0, 2.0, -2.0]
    screen_grid(deltas; kwargs...) = screen_feasible_additive_shifts(
        data, :A; baseline = Symbol[], policy, deltas, folds = 2, learners_trt = (:mean,),
        kwargs...,
    )
    components = (:magnitude, :dispersion, :burden, :coverage)
    original = screen_grid(grid)
    @test isequal(original, screen_grid(grid; min_fraction_shifted = 0.0, min_relative_ess = 0.0))
    adaptive = screen_grid(grid; loss_components = components)
    @test isequal(adaptive,
        screen_grid(grid; loss_components = components, method = :adaptive_normalisation))
    diagnostics = propertynames(original[:, Not(:selected)])
    @test adaptive[:, diagnostics] == original[:, diagnostics]
    @test metadata(adaptive, "direction_status") == metadata(original, "direction_status")
    @test metadata(adaptive, "loss_components") == components
    @test metadata(adaptive, "method") == :adaptive_normalisation
    @test metadata(adaptive, "sd_scale") == policy.sd_scale
    @test metadata(adaptive, "constraints") ==
        (min_fraction_shifted = nothing, min_relative_ess = nothing)
    @test adaptive.eligible[3] && isnan(adaptive.selection_loss[3]) && !adaptive.selected[3]

    # Reconstruct the loss independently using the public diagnostics.
    standardise(x) = (x .- mean(x)) ./ std(x)
    for (direction, sign) in ((:increase, 1), (:decrease, -1))
        rows = adaptive[sign .* adaptive.effective_shift .> 0, :]
        magnitude = -abs.(rows.effective_shift) ./ policy.sd_scale
        dispersion = 1 ./ rows.relative_ess .- 1
        burden = rows.fraction_shifted .* rows.delta .^ 2
        limited_coverage = (1 .- rows.fraction_shifted) .^ 2
        @test rows.loss_magnitude ≈ standardise(magnitude)
        @test rows.loss_dispersion ≈ standardise(dispersion)
        @test rows.loss_burden ≈ standardise(burden)
        @test rows.loss_coverage ≈ standardise(limited_coverage)
        expected = rows.loss_magnitude + rows.loss_dispersion + rows.loss_burden + rows.loss_coverage
        @test rows.selection_loss ≈ expected
        @test only(rows.delta[rows.selected]) == rows.delta[argmin(expected)]
        weights = metadata(adaptive, "loss_weights")[direction]
        @test weights.magnitude ≈ inv(std(magnitude))
        @test weights.dispersion ≈ inv(std(dispersion))
        @test weights.burden ≈ inv(std(burden))
        @test weights.coverage ≈ inv(std(limited_coverage))
    end

    # Duplicates and opposite directions leave the reference grid unchanged.
    subset = screen_grid([2.0, 4.0, 1.0, 2.0, -2.0, 0.0];
        loss_components = components, min_fraction_shifted = 0.75)
    @test !subset.eligible[2] && isfinite(subset.selection_loss[2])
    @test subset.selection_loss[1] == subset.selection_loss[4]
    @test subset.loss_magnitude[1] == subset.loss_magnitude[4]
    @test subset.selection_loss[5] == 0.0 && subset.selected[5]
    @test all(iszero, metadata(subset, "loss_weights").decrease)
    positive = screen_grid([2.0, 4.0, 1.0]; loss_components = components)
    @test positive.selection_loss ≈ subset.selection_loss[1:3]
    @test metadata(positive, "loss_weights").increase == metadata(subset, "loss_weights").increase
    @test metadata(positive, "loss_weights").decrease === nothing

    coverage = screen_grid(grid; loss_components = (:coverage,))
    @test isequal(coverage.loss_coverage, coverage.selection_loss)
    @test coverage.selection_loss[[1, 4, 6]] == [0.25, 0.0, 0.0]
    @test metadata(coverage, "loss_weights").increase == (coverage = 1.0,)
    @test coverage.delta[coverage.selected] == [1.0, -1.0]
    custom = screen_grid(grid;
        loss_components = (cost = r -> abs(r.delta), constant = r -> 1))
    @test custom.delta[custom.selected] == [1.0, -1.0]
    @test metadata(custom, "loss_components") == (:cost, :constant)
    @test isequal(custom.loss_cost + custom.loss_constant, custom.selection_loss)
    @test all(iszero, custom.loss_constant[grid .!= 0])
    @test metadata(custom, "loss_weights").increase.constant == 0.0
    rescaled = screen_grid(grid;
        loss_components = (cost = r -> 1e200 * abs(r.delta), constant = r -> 1))
    @test rescaled.selection_loss[custom.selected] ≈ custom.selection_loss[custom.selected]
    @test rescaled.selected == custom.selected
    tied = screen_grid([4.0, 2.0]; loss_components = (coverage = r -> 1.0,))
    @test tied.selected == [false, true]
    @test tied.selection_loss == [1.0, 1.0]
    @test_throws ArgumentError screen_grid(grid; method = :unknown)
    for invalid in ((), (;), :magnitude, (:unknown,), (:burden, :burden), (bad = 1,))
        @test_throws ArgumentError screen_grid(grid; loss_components = invalid)
    end
    @test_throws ArgumentError screen_grid(grid; loss_components = (bad = r -> NaN,))
    for invalid in (-0.01, 1.01, NaN, Inf)
        @test_throws ArgumentError screen_grid(grid; min_fraction_shifted = invalid)
        @test_throws ArgumentError screen_grid(grid; min_relative_ess = invalid)
    end
end

@testset "Hard minima restrict selection without changing adaptive losses" begin
    data = DataFrame(A = [1.0, 1.5, 2.5, 3.0])
    policy = feasible_additive_shift_policy(0.0, 4.0; sd_scale = 0.5)
    deltas = [1.0, 2.0, 3.0, 4.0, -1.0, -2.0, -3.0, -4.0, 0.0, 20.0]
    screen(; kwargs...) = screen_feasible_additive_shifts(data, :A;
        baseline = Symbol[], policy, deltas, folds = 2, learners_trt = (:mean,),
        loss_components = (:magnitude, :coverage), kwargs...)

    soft = screen()
    @test all(soft.eligible)
    @test all(isnan, soft.selection_loss[end-1:end])
    @test soft.delta[soft.selected] == [2.0, -2.0]
    coverage_only = screen(min_fraction_shifted = 0.75)
    support_only = screen(min_relative_ess = 0.3)
    hybrid = screen(min_fraction_shifted = 0.75, min_relative_ess = 0.3)
    excluded = screen(min_fraction_shifted = 0.75, min_relative_ess = 1.0)
    @test coverage_only.eligible == (soft.fraction_shifted .>= 0.75)
    @test support_only.eligible == (soft.relative_ess .>= 0.3)
    @test hybrid.eligible == (coverage_only.eligible .& support_only.eligible)
    @test metadata(hybrid, "constraints") == (min_fraction_shifted = 0.75, min_relative_ess = 0.3)
    @test hybrid.delta[hybrid.selected] == [1.0, -1.0]
    @test !any(excluded.eligible) && !any(excluded.selected)
    @test metadata(excluded, "direction_status") ==
        (increase = :no_eligible_candidate, decrease = :no_eligible_candidate)
    for report in (coverage_only, support_only, hybrid, excluded)
        @test metadata(report, "loss_weights") == metadata(soft, "loss_weights")
        @test isequal(report.selection_loss, soft.selection_loss)
        @test isequal(report.loss_magnitude, soft.loss_magnitude)
        @test isequal(report.loss_coverage, soft.loss_coverage)
    end

    # Custom losses also see the full valid grid, even if a minimum excludes every shift.
    custom = screen(min_relative_ess = 1.0, loss_components = (
        magnitude = r -> -abs(r.effective_shift) / policy.sd_scale,
        limited_coverage = r -> (1 - r.fraction_shifted)^2,
    ))
    @test !any(custom.selected)
    @test isequal(custom.selection_loss, soft.selection_loss)
    @test isequal(custom.loss_limited_coverage, soft.loss_coverage)
end
