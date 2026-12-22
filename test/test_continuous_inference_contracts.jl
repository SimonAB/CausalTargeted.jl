using Test, StableRNGs, DataFrames, Statistics
import CausalDynamics, CausalTargeted

@testset "retained continuous LMTP joint influences" begin
    rng = StableRNG(901)
    w = randn(rng, 180)
    a = 1 ./ (1 .+ exp.(-0.4 .* w .- randn(rng, 180)))
    data = DataFrame(W = w, A = a, Y = 0.8 .* a .+ 0.5 .* w .+ randn(rng, 180))
    policy = CausalTargeted.smooth_bounded_logit_shift_policy(0.0, 1.0)
    grid = CausalTargeted.run_lmtp_grid(
        data, :A, :Y; baseline = [:W], deltas = [0.5, 0.0, 0.2],
        folds = 3, simultaneous = true, n_boot_sim = 79, policy = policy,
        weight_truncation = false,
        learners_outcome = (:glm,), learners_trt = (:glm,),
        parallel = false, retain_influence = true, rng = StableRNG(902),
    )
    retained = metadata(grid, "causal_targeted_lmtp_joint_influence")
    @test retained.interpretation === :sampling
    @test retained.contribution_scale === :unscaled_unit_influence
    @test size(retained.values, 1) == nrow(data)
    @test length(retained.ids) == nrow(data)
    @test length(retained.estimate) == size(retained.values, 2)
    @test retained.labels == [(stratum = "full_population", delta = d) for d in [0.2, 0.5]]
    # The stored unit contributions reproduce marginal SEs and paired contrasts.
    for (j, label) in enumerate(retained.labels)
        row = only(eachrow(grid[(grid.stratum .== label.stratum) .& (grid.delta .== label.delta), :]))
        @test row.se ≈ std(retained.values[:, j]) / sqrt(size(retained.values, 1)) rtol=1e-10
    end
    paired = retained.values[:, 2] - retained.values[:, 1]
    direct_contrast_se = std(paired) / sqrt(length(paired))
    Σ = cov(retained.values) / size(retained.values, 1)
    contrast_se = sqrt(Σ[2,2] + Σ[1,1] - 2Σ[2,1])
    @test contrast_se ≈ direct_contrast_se rtol=1e-12
    @test grid.lwr_sim[2] <= grid.est[2] <= grid.upr_sim[2]

    refused = CausalTargeted.run_lmtp_grid(
        data, :A, :Y; baseline = [:W], deltas = [0.0, 0.4], folds = 2,
        simultaneous = false, parallel = false, retain_influence = true,
        rng = StableRNG(903),
    )
    refusal_meta = metadata(refused, "causal_targeted_lmtp_joint_influence")
    @test :unsupported_clamped_policy in refusal_meta.unavailable.inference_status
    @test :trivial ∉ refusal_meta.unavailable.inference_status
    @test isempty(refusal_meta.labels)
    @test size(refusal_meta.values, 2) == 0
    @test_throws ArgumentError CausalTargeted.run_lmtp_grid(
        DataFrames.transform(data, :W => DataFrames.ByRow(x -> x > 0 ? "a" : "b") => :G),
        :A, :Y; baseline = [:W], stratify_by = :G, deltas = [0.2],
        retain_influence = true, parallel = false,
    )
    @test_throws ArgumentError CausalTargeted.run_lmtp_grid(
        data, :A, :Y; baseline=[:W], deltas=[0.2,0.2], retain_influence=true)
    @test_throws ArgumentError CausalTargeted.run_lmtp_grid(
        data, :A, :Y; baseline=[:W], deltas=[-0.0, 0.0], policy=policy,
        weight_truncation=false, retain_influence=true)
    @test_throws ArgumentError CausalTargeted.run_lmtp_grid(
        data, :A, :Y; baseline=[:W], deltas=[NaN], policy=policy,
        weight_truncation=false)
    @test_throws ArgumentError CausalTargeted.run_lmtp_grid(
        data, :A, :Y; baseline=[:W], deltas=[Inf], policy=policy,
        weight_truncation=false)
    @test_throws ArgumentError CausalTargeted.run_lmtp_grid(
        data, :A, :Y; baseline=[:W], deltas=[NaN])

    default_grid = CausalTargeted.run_lmtp_grid(
        data, :A, :Y; baseline = [:W], deltas = [0.0, 0.2],
        folds = 2, simultaneous = false, policy = policy,
        weight_truncation = false,
        learners_outcome = (:glm,), learners_trt = (:glm,),
        parallel = false, rng = StableRNG(904),
    )
    @test metadata(default_grid, "causal_targeted_lmtp_joint_influence", nothing) === nothing

    # Non-finite requested_shift in a degenerate stratum (stratum_sd with constant exposure)
    const_stratum_df = vcat(
        DataFrames.transform(data[1:90, :], :W => (_ -> "varying") => :G),
        DataFrame(W = data.W[91:180], A = fill(0.5, 90), Y = data.Y[91:180], G = fill("constant", 90)),
    )
    degen_grid = @test_logs (:warn, r"Hard-clamped continuous LMTP") CausalTargeted.run_lmtp_grid(
        const_stratum_df, :A, :Y;
        baseline = [:W], stratify_by = :G, shift_scale = "stratum_sd",
        deltas = [0.0, 0.2], folds = 2, simultaneous = false,
        learners_outcome = (:glm,), learners_trt = (:glm,),
        parallel = false, rng = StableRNG(905),
    )
    const_nz = only(eachrow(degen_grid[(degen_grid.stratum .== "constant") .& (degen_grid.delta .== 0.2), :]))
    @test const_nz.inference_status === :unsupported_continuous_policy
    @test isnan(const_nz.lower_q) && isnan(const_nz.upper_q)
    @test isnan(const_nz.est) && isnan(const_nz.se)
    # DataFrame default metadata is intentionally not copied to a row subset.
    subset = grid[grid.delta .== 0.2, :]
    @test metadata(subset, "causal_targeted_lmtp_joint_influence", nothing) === nothing

    if isdefined(CausalDynamics, :joint_uncertainty)
        bridge_labels = [Symbol("delta_", replace(string(label.delta), "." => "_"))
                         for label in retained.labels]
        bridge = CausalDynamics.joint_uncertainty(
            bridge_labels, retained.estimate; kind = :sampling,
            context = (population = :synthetic, conditioning = :observed, unit = :individual),
            rows = retained.values, ids = retained.ids, source = :influence,
        )
        @test CausalDynamics.joint_covariance(bridge) ≈ cov(retained.values) / nrow(data)
    end
end

@testset "Smooth bounded logit-shift policy" begin
    policy = CausalTargeted.smooth_bounded_logit_shift_policy(0.0, 1.0)
    exposure = [0.05, 0.2, 0.5, 0.8, 0.95]
    shifted = CausalTargeted.apply_policy_values(exposure, 0.35, policy)
    restored = CausalTargeted.apply_policy_values(shifted, -0.35, policy)

    @test all(0 .< shifted .< 1)
    @test issorted(shifted)
    @test restored ≈ exposure
    mask = BitVector([true, false, true, false, true])
    masked = CausalTargeted.apply_policy_values(exposure, 0.35, policy; stratum_mask = mask)
    @test masked[.!mask] == exposure[.!mask]
    @test masked[mask] ≈ shifted[mask]
    @test_throws ArgumentError CausalTargeted.smooth_bounded_logit_shift_policy(1.0, 1.0)

    data_rng = StableRNG(994)
    z = randn(data_rng, 240)
    a = 1 ./ (1 .+ exp.(-z))
    w = randn(data_rng, length(a))
    y = 1.1 .+ 0.5 .* a .+ 0.6 .* w .+ 0.2 .* randn(data_rng, length(a))
    data = DataFrame(A = a, W = w, Y = y)
    grid = CausalTargeted.run_lmtp_grid(
        data, :A, :Y;
        baseline = [:W], deltas = [0.0, 0.35],
        policy = policy, weight_truncation = false,
        learners_outcome = (:glm,), learners_trt = (:glm,),
        folds = 3, simultaneous = false, parallel = false,
        rng = StableRNG(995),
    )
    smooth = grid[grid.delta .== 0.35, :]
    @test only(smooth.inference_status) === :available
    @test isfinite(only(smooth.se))
    @test isfinite(only(smooth.lwr)) && isfinite(only(smooth.upr))
    @test only(smooth.lwr) < only(smooth.est) < only(smooth.upr)

    uncached = CausalTargeted.run_lmtp_grid(
        data, :A, :Y;
        baseline = [:W], deltas = [0.35],
        policy = policy, weight_truncation = false,
        learners_outcome = (:glm,), learners_trt = (:glm,),
        folds = 3, simultaneous = false, parallel = false,
        cache_nuisances = false, rng = StableRNG(995),
    )
    @test only(uncached.inference_status) === :available
    @test isfinite(only(uncached.se))

    outside = DataFrame(A = [-0.01, 0.2, 0.5, 0.8, 1.01], W = zeros(5), Y = ones(5))
    @test_throws ArgumentError CausalTargeted.run_lmtp_grid(
        outside, :A, :Y;
        baseline = [:W], deltas = [0.2], policy = policy,
        weight_truncation = false, folds = 2, simultaneous = false,
        parallel = false,
    )
end

@testset "Continuous quantile-clamped policies do not claim inference" begin
    data, _ = CausalTargeted.simulate_linear_mtp(100; rng = StableRNG(991))
    grid = @test_logs (:warn, r"Hard-clamped continuous LMTP") CausalTargeted.run_lmtp_grid(
        data, :A, :Y; baseline = [:W],
        deltas = [0.0, 0.4], folds = 2, simultaneous = false,
        parallel = false, rng = StableRNG(992),
    )
    nonzero = grid[grid.delta .!= 0, :]
    @test all(nonzero.inference_status .== :unsupported_clamped_policy)
    @test all(isnan, nonzero.se)
    @test all(isnan, nonzero.lwr)
    @test all(isnan, nonzero.upr)
    @test all(grid.truncation_selection .== :prespecified)
    point = CausalTargeted.run_lmtp_contrast(data, :A, :Y; baseline = [:W],
        folds = 2, rng = StableRNG(993))
    @test point.inference_status === :unsupported_continuous_point_intervention
    @test isnan(point.se) && isnan(point.lower) && isnan(point.upper)
    @test isfinite(point.estimate)
end
