using CausalTargeted
using DataFrames
using Distributions
using Random
using StableRNGs
using Statistics
using Test

@testset "Blocked cluster-summary & permutation inference" begin
    @testset "1. Exact blocked permutation (4 blocks × 3 arms = 1,296)" begin
        # 4 blocks, 3 arms ("R", "SS", "SC"), 1 cluster per arm per block -> (3!)^4 = 1296
        function make_blocked_data(; effect_ss::Float64 = 0.0, effect_sc::Float64 = 0.0,
                seed::Int = 101, numeric_block::Bool = false)
            rng = StableRNG(seed)
            blocks = String[]
            clusters = String[]
            arms = String[]
            x1 = Float64[]
            x_cat = String[]
            y = Float64[]
            y_bin = Int[]

            block_effects = [-0.6, 0.2, 0.9, -0.3]
            for b in 1:4
                for (arm, eff) in (("R", 0.0), ("SS", effect_ss), ("SC", effect_sc))
                    cid = "b$(b)_$(arm)"
                    c_re = 0.12 * randn(rng)
                    for i in 1:8
                        xi = randn(rng)
                        cat = isodd(i) ? "L1" : "L2"
                        cat_eff = cat == "L2" ? 0.8 : 0.0
                        μ = 1.0 + block_effects[b] + eff + 1.2 * xi + cat_eff + c_re
                        yi = μ + 0.2 * randn(rng)
                        p = 1.0 / (1.0 + exp(-(0.2 * block_effects[b] + eff + 0.8 * xi + 0.5 * c_re)))
                        push!(blocks, "B$b")
                        push!(clusters, cid)
                        push!(arms, arm)
                        push!(x1, xi)
                        push!(x_cat, cat)
                        push!(y, yi)
                        push!(y_bin, rand(rng) < p ? 1 : 0)
                    end
                end
            end
            blk_col = numeric_block ? [parse(Int, b[2:end]) for b in blocks] : blocks
            return DataFrame(block = blk_col, cluster = clusters, arm = arms,
                x1 = x1, x_cat = x_cat, y = y, y_bin = y_bin)
        end

        df_null = make_blocked_data(; effect_ss = 0.0, effect_sc = 0.0, seed = 202)
        res_null = cluster_permutation_contrast(
            df_null, :arm, :y;
            arm_hi = "SS", arm_ref = "R", cluster = :cluster, block = :block,
        )
        @test res_null isa ClusterPermutationResult
        @test res_null.method === :exact
        @test res_null.n_permutations == 1296
        @test length(res_null.null_distribution) == 1296
        @test res_null.n_blocks == 4
        @test res_null.n_clusters_hi == 4
        @test res_null.n_clusters_ref == 4
        @test res_null.df == 3.0
        @test res_null.metadata.ci_method === :blocked_paired_t
        @test res_null.metadata.contrast_type === :average_within_block_difference
        @test res_null.metadata.method === :exact
        @test res_null.p_value > 0.1
        @test res_null.lower < 0.0 < res_null.upper

        # Strong signal: SS shifted up in every block -> extreme two-sided p = 2/1296
        df_sig = make_blocked_data(; effect_ss = 4.0, effect_sc = 2.0, seed = 203)
        res_sig = cluster_permutation_contrast(
            df_sig, :arm, :y;
            arm_hi = "SS", arm_ref = "R", cluster = :cluster, block = :block,
        )
        @test res_sig.method === :exact
        @test res_sig.n_permutations == 1296
        @test res_sig.p_value ≈ 2 / 1296 atol = 1e-12
        @test res_sig.estimate > 2.0
        @test res_sig.lower > 0.0

        # Hand-verify blocked paired t-CI and estimate on cluster summaries
        cs = res_sig.cluster_summaries
        @test nrow(cs) == 12
        d_hand = [
            cs.summary[findfirst(i -> cs.block[i] == "B$b" && cs.arm[i] == "SS", 1:nrow(cs))] -
            cs.summary[findfirst(i -> cs.block[i] == "B$b" && cs.arm[i] == "R", 1:nrow(cs))]
            for b in 1:4
        ]
        @test res_sig.estimate ≈ mean(d_hand) atol = 1e-12
        @test res_sig.se ≈ std(d_hand) / sqrt(4) atol = 1e-12
        t_crit = quantile(TDist(3), 0.975)
        @test res_sig.lower ≈ mean(d_hand) - t_crit * res_sig.se atol = 1e-12
        @test res_sig.upper ≈ mean(d_hand) + t_crit * res_sig.se atol = 1e-12

        # Covariate adjustment reduces residual noise and sharpens SE
        res_adj = cluster_permutation_contrast(
            df_sig, :arm, :y;
            arm_hi = "SS", arm_ref = "R", cluster = :cluster, block = :block,
            covariates = [:x1, :x_cat], family = :gaussian,
        )
        @test res_adj.method === :exact
        @test res_adj.n_permutations == 1296
        @test res_adj.p_value ≈ 2 / 1296 atol = 1e-12
        @test res_adj.se < res_sig.se
        @test res_adj.metadata.covariate_adjustment === :gaussian_residuals

        # Numeric block IDs are treated categorically in covariate adjustment
        df_num_blk = make_blocked_data(; effect_ss = 4.0, effect_sc = 2.0, seed = 203, numeric_block = true)
        res_num_blk = cluster_permutation_contrast(
            df_num_blk, :arm, :y;
            arm_hi = "SS", arm_ref = "R", cluster = :cluster, block = :block,
            covariates = [:x1, :x_cat], family = :gaussian,
        )
        @test res_num_blk.estimate ≈ res_adj.estimate atol = 1e-12
        @test res_num_blk.se ≈ res_adj.se atol = 1e-12
        @test res_num_blk.p_value ≈ res_adj.p_value atol = 1e-12

        # Binomial covariate adjustment
        df_bin = make_blocked_data(; effect_ss = 2.5, effect_sc = 0.0, seed = 204)
        res_bin = cluster_permutation_contrast(
            df_bin, :arm, :y_bin;
            arm_hi = "SS", arm_ref = "R", cluster = :cluster, block = :block,
            covariates = [:x1], family = :binomial,
        )
        @test res_bin.method === :exact
        @test res_bin.n_permutations == 1296
        @test res_bin.metadata.covariate_adjustment === :binomial_residuals
        @test res_bin.estimate > 0.2
        @test res_bin.p_value < 0.05
    end

    @testset "2. Unblocked Monte Carlo permutation & pooled t-CI" begin
        rng = StableRNG(301)
        # 16 clusters (8 hi, 8 ref) -> C(16, 8) = 12,870 > exact_limit = 10_000 -> Monte Carlo
        clusters = String[]
        arms = String[]
        y = Float64[]
        for k in 1:16
            arm = k <= 8 ? "HI" : "REF"
            eff = arm == "HI" ? 1.5 : 0.0
            c_re = 0.3 * randn(rng)
            for _ in 1:6
                push!(clusters, "u$k")
                push!(arms, arm)
                push!(y, eff + c_re + 0.2 * randn(rng))
            end
        end
        df_un = DataFrame(cluster = clusters, arm = arms, y = y)

        res_mc = cluster_permutation_contrast(
            df_un, :arm, :y;
            arm_hi = "HI", arm_ref = "REF", cluster = :cluster,
            rng = StableRNG(302),
        )
        @test res_mc.method === :monte_carlo
        @test res_mc.n_permutations == 2000
        @test length(res_mc.null_distribution) == 2000
        @test res_mc.n_blocks == 0
        @test res_mc.n_clusters_hi == 8
        @test res_mc.n_clusters_ref == 8
        @test res_mc.df == 14.0
        @test res_mc.metadata.ci_method === :pooled_cluster_t
        @test res_mc.p_value ≈ (1 + count(t -> abs(t) >= abs(res_mc.estimate) - 1e-12, res_mc.null_distribution)) / 2001
        @test res_mc.p_value < 0.01

        # Verify pooled two-sample t-CI manually
        cs = res_mc.cluster_summaries
        s_hi = cs.summary[cs.arm .== "HI"]
        s_ref = cs.summary[cs.arm .== "REF"]
        s2_p = (7 * var(s_hi) + 7 * var(s_ref)) / 14
        se_hand = sqrt(s2_p * (1 / 8 + 1 / 8))
        @test res_mc.estimate ≈ mean(s_hi) - mean(s_ref) atol = 1e-12
        @test res_mc.se ≈ se_hand atol = 1e-12
        t_crit = quantile(TDist(14), 0.975)
        @test res_mc.lower ≈ res_mc.estimate - t_crit * se_hand atol = 1e-12
        @test res_mc.upper ≈ res_mc.estimate + t_crit * se_hand atol = 1e-12

        # Explicit n_perm overrides exact enumeration even when total_perms <= exact_limit
        res_forced_mc = cluster_permutation_contrast(
            df_un, :arm, :y;
            arm_hi = "HI", arm_ref = "REF", cluster = :cluster,
            n_perm = 250, exact_limit = 50_000, rng = StableRNG(303),
        )
        @test res_forced_mc.method === :monte_carlo
        @test res_forced_mc.n_permutations == 250
    end

    @testset "3. Missingness handling & validation errors" begin
        df = DataFrame(
            block = ["B1", "B1", "B1", "B1", "B2", "B2", "B2", "B2"],
            cluster = ["c1", "c1", "c2", "c2", "c3", "c3", "c4", "c4"],
            arm = ["HI", "HI", "REF", "REF", "HI", "HI", "REF", "REF"],
            y = Union{Missing, Float64}[2.1, 2.3, 0.2, 0.4, 2.5, missing, 0.1, 0.3],
        )

        @test_throws ArgumentError cluster_permutation_contrast(
            df, :arm, :y; arm_hi = "HI", arm_ref = "REF", cluster = :cluster,
            block = :block, handle_missing = :error,
        )
        res_drop = cluster_permutation_contrast(
            df, :arm, :y; arm_hi = "HI", arm_ref = "REF", cluster = :cluster,
            block = :block, handle_missing = :drop,
        )
        res_cc = cluster_permutation_contrast(
            dropmissing(df), :arm, :y; arm_hi = "HI", arm_ref = "REF", cluster = :cluster,
            block = :block, handle_missing = :error,
        )
        @test res_drop.estimate ≈ res_cc.estimate atol = 1e-12
        @test res_drop.p_value ≈ res_cc.p_value atol = 1e-12
        @test res_drop.metadata.n_rows_input == 8
        @test res_drop.metadata.n_rows_used == 7

        # Cluster spanning multiple arms
        df_bad_arm = dropmissing(df)
        df_bad_arm.arm[2] = "REF"
        @test_throws ArgumentError cluster_permutation_contrast(
            df_bad_arm, :arm, :y; arm_hi = "HI", arm_ref = "REF", cluster = :cluster,
        )

        # Cluster spanning multiple blocks
        df_bad_blk = dropmissing(df)
        df_bad_blk.block[2] = "B2"
        @test_throws ArgumentError cluster_permutation_contrast(
            df_bad_blk, :arm, :y; arm_hi = "HI", arm_ref = "REF", cluster = :cluster, block = :block,
        )

        # Missing arm_hi or arm_ref
        df_clean = dropmissing(df)
        @test_throws ArgumentError cluster_permutation_contrast(
            df_clean, :arm, :y; arm_hi = "MISSING_ARM", arm_ref = "REF", cluster = :cluster,
        )
        @test_throws ArgumentError cluster_permutation_contrast(
            df_clean, :arm, :y; arm_hi = "HI", arm_ref = "HI", cluster = :cluster,
        )
        @test_throws ArgumentError cluster_permutation_contrast(
            df_clean, :arm, :y; arm_hi = "HI", arm_ref = "REF", cluster = :cluster,
            permutation_scope = :invalid,
        )
    end

    @testset "permutation_scope :global vs :pairwise (issue #52)" begin
        # 3 arms x 4 blocks -> global = 3!^4 = 1296; pairwise = 2^4 = 16 (min p = 0.125)
        rows = NamedTuple[]
        for b in 1:4
            for (arm, shift) in [("A1", 0.0), ("A2", 2.0), ("A3", 5.0)]
                cid = "B$(b)_$(arm)"
                for u in 1:4
                    push!(rows, (block = "B$b", cluster = cid, arm = arm, y = shift + 0.1 * u))
                end
            end
        end
        df3 = DataFrame(rows)
        res_global = cluster_permutation_contrast(
            df3, :arm, :y; arm_hi = "A3", arm_ref = "A1",
            cluster = :cluster, block = :block, permutation_scope = :global,
        )
        res_pair = cluster_permutation_contrast(
            df3, :arm, :y; arm_hi = "A3", arm_ref = "A1",
            cluster = :cluster, block = :block, permutation_scope = :pairwise,
        )
        @test res_global.estimate ≈ res_pair.estimate atol = 1e-12
        @test res_global.n_permutations == 1296
        @test res_pair.n_permutations == 16
        @test res_global.metadata.permutation_scope === :global
        @test res_pair.metadata.permutation_scope === :pairwise
        @test res_pair.metadata.min_attainable_p_value ≈ 2 / 16 atol = 1e-12
        @test res_pair.metadata.min_p_exceeds_alpha == true
        @test res_pair.p_value ≈ 2 / 16 atol = 1e-12
        @test res_global.p_value < res_pair.p_value
    end
end
