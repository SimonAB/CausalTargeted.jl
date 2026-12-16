# SPDX-License-Identifier: MIT

@isdefined(Test) || using Test
@isdefined(CausalTargeted) || using CausalTargeted
@isdefined(DataFrames) || using DataFrames
@isdefined(StableRNGs) || using StableRNGs
@isdefined(Statistics) || using Statistics

@testset "Sensitivity bounds (MSM Λ-bounds, Rosenbaum Γ-bounds, Manski bounds)" begin
    msb = CausalTargeted.marginal_sensitivity_bounds
    rgb = CausalTargeted.rosenbaum_gamma_bounds
    mb = CausalTargeted.manski_bounds

    @testset "Marginal sensitivity bounds (vector & DataFrame API)" begin
        rng = StableRNG(202601)
        n = 400
        x = randn(rng, n)
        e_hat = 1.0 ./ (1.0 .+ exp.(-(0.6 .* x)))
        a = Int.(rand(rng, n) .< e_hat)
        y = 1.8 .* a .+ 0.7 .* x .+ 0.4 .* randn(rng, n)

        lambdas = [1.0, 1.25, 1.5, 2.0, 4.0]
        res = msb(y, a, e_hat; lambdas = lambdas, level = 0.95)

        @test length(res.bounds) == length(lambdas)
        @test res.level == 0.95

        # Exact collapse at Λ = 1.0 to unconfounded Hájek IPW estimate
        b1 = res.bounds[1]
        @test b1.lambda == 1.0
        @test b1.lower == b1.upper
        @test b1.lower ≈ res.estimate atol = 1e-12
        @test b1.se_lower == b1.se_upper
        @test b1.se_lower > 0.0
        @test b1.inference_status === :available
        @test (b1.upper - b1.ci_lower) ≈ (b1.ci_upper - b1.upper) atol = 1e-12
        @test b1.excludes_zero

        # Manual Hájek IPW check at Λ = 1.0
        w1 = ifelse.(a .== 1, 1.0 ./ e_hat, 0.0)
        w0 = ifelse.(a .== 0, 1.0 ./ (1.0 .- e_hat), 0.0)
        ate_hajek = sum(w1 .* y) / sum(w1) - sum(w0 .* y) / sum(w0)
        @test b1.lower ≈ ate_hajek atol = 1e-12

        # Strict monotonicity in Λ
        for k in 1:(length(res.bounds) - 1)
            bk = res.bounds[k]
            bn = res.bounds[k + 1]
            @test bn.lower <= bk.lower <= bk.upper <= bn.upper
            @test bn.lower < bk.lower
            @test bk.upper < bn.upper
            @test bk.ci_lower <= bk.lower <= bk.upper <= bk.ci_upper
        end

        # Tipping lambda matches smallest Λ whose bound interval includes 0
        y_mod = 0.4 .* a .+ 0.7 .* x .+ 0.4 .* randn(rng, n)
        res_mod = msb(y_mod, a, e_hat; lambdas = lambdas)
        expected_tip = findfirst(r -> !r.excludes_zero, res_mod.bounds)
        @test res_mod.tipping_lambda == (expected_tip === nothing ? nothing : res_mod.bounds[expected_tip].lambda)
        @test res_mod.tipping_lambda !== nothing

        # Tipping lambda is nothing when strong signal excludes zero across all tested Λ
        y_strong = 10.0 .* a .+ 0.2 .* randn(rng, n)
        res_strong = msb(y_strong, a, e_hat; lambdas = [1.0, 1.25, 1.5])
        @test all(r -> r.excludes_zero, res_strong.bounds)
        @test res_strong.tipping_lambda === nothing

        # Unsorted input lambdas are sorted and tipping_lambda still finds smallest
        res_unsorted = msb(y_mod, a, e_hat; lambdas = [4.0, 1.0, 2.0, 1.25])
        @test [r.lambda for r in res_unsorted.bounds] == [1.0, 1.25, 2.0, 4.0]
        @test res_unsorted.tipping_lambda == res_mod.tipping_lambda

        # Shift invariance of ATE bounds
        res_shifted = msb(y .+ 50.0, a, e_hat; lambdas = lambdas)
        for (r1, r2) in zip(res.bounds, res_shifted.bounds)
            @test r1.lower ≈ r2.lower atol = 1e-10
            @test r1.upper ≈ r2.upper atol = 1e-10
            @test r1.se_lower ≈ r2.se_lower atol = 1e-10
            @test r1.se_upper ≈ r2.se_upper atol = 1e-10
        end

        # DataFrame convenience method (with and without outcome adjustment, and empty covariates)
        df = DataFrame(Y = y, A = a, X = x)
        res_df = msb(df, :Y, :A, [:X]; lambdas = [1.0, 1.5, 2.0])
        res_df_noadj = msb(df, :Y, :A, [:X]; lambdas = [1.0, 1.5, 2.0], adjust_outcome = false)
        @test res_df.bounds[1].lower == res_df.bounds[1].upper
        @test res_df.bounds[1].lower ≈ res_df_noadj.bounds[1].lower atol = 1e-12
        @test all(b -> b.inference_status === :unaccounted_propensity_fit, res_df.bounds)
        @test all(b -> isnan(b.se_lower) && ismissing(b.ci_excludes_zero), res_df.bounds)
        @test res_df.ci_tipping_lambda === nothing
        res_known_adjusted = msb(y, a, e_hat; lambdas = [1.0, 2.0], covariates = hcat(ones(n), x))
        @test res_known_adjusted.bounds[1].inference_status === :available
        @test res_known_adjusted.bounds[2].inference_status === :unaccounted_outcome_fit
        @test isnan(res_known_adjusted.bounds[2].ci_upper)
        for k in 1:(length(res_df.bounds) - 1)
            @test res_df.bounds[k + 1].lower <= res_df.bounds[k].lower <= res_df.bounds[k].upper <= res_df.bounds[k + 1].upper
        end
        # Outcome adjustment should tighten bounds when X explains outcome variance
        @test (res_df.bounds[end].upper - res_df.bounds[end].lower) <
              (res_df_noadj.bounds[end].upper - res_df_noadj.bounds[end].lower)

        res_empty_cov = msb(df, :Y, :A, Symbol[]; lambdas = [1.0, 1.5])
        @test res_empty_cov.bounds[1].lower ≈ mean(y[a .== 1]) - mean(y[a .== 0]) atol = 1e-12
    end

    @testset "Marginal sensitivity bounds cover true ATE under Λ*-confounded DGP" begin
        rng = StableRNG(7788)
        n = 4000
        x = randn(rng, n)
        # Bounded confounder U ∈ {-1, +1}; log-odds shift ±0.5*log(Λ*) guarantees
        # exact odds-ratio confounding ≤ Λ* = 2.0 relative to true marginal e(X) = E[e(X, U) | X].
        lambda_star = 2.0
        half_log_lam = 0.5 * log(lambda_star)
        u = rand(rng, (-1.0, 1.0), n)
        eta_x = 0.5 .* x
        p_xu = 1.0 ./ (1.0 .+ exp.(-(eta_x .+ half_log_lam .* u)))
        a = Int.(rand(rng, n) .< p_xu)

        true_ate = 1.5
        y0 = 0.8 .* x .+ 1.2 .* u .+ 0.3 .* randn(rng, n)
        y1 = y0 .+ true_ate
        y = ifelse.(a .== 1, y1, y0)

        # True marginal propensity e(X) = 0.5 * (expit(eta_x + h) + expit(eta_x - h))
        e_true = 0.5 .* (
            1.0 ./ (1.0 .+ exp.(-(eta_x .+ half_log_lam))) .+
            1.0 ./ (1.0 .+ exp.(-(eta_x .- half_log_lam)))
        )

        res = msb(y, a, e_true; lambdas = [1.0, 1.5, 2.0, 2.5])
        # Unconfounded estimate is biased upward by positive confounding through U
        @test res.estimate > true_ate + 0.1
        # At Λ = Λ* = 2.0 (and 2.5), true ATE lies strictly inside [lower, upper]
        b_lam2 = res.bounds[3]
        @test b_lam2.lambda == 2.0
        @test b_lam2.lower <= true_ate <= b_lam2.upper

        # Also check DataFrame logistic-PS convenience method covers true ATE at Λ = 2.0
        df = DataFrame(Y = y, A = a, X = x)
        res_df = msb(df, :Y, :A, [:X]; lambdas = [1.0, 2.0, 2.5])
        @test res_df.bounds[2].lower <= true_ate <= res_df.bounds[2].upper
    end

    @testset "Marginal sensitivity bounds input validation" begin
        y = [1.0, 2.0, 3.0, 4.0]
        a = [0, 0, 1, 1]
        e = [0.4, 0.5, 0.5, 0.6]

        @test_throws ArgumentError msb(y, a, e; lambdas = [0.9, 1.0])
        @test_throws ArgumentError msb(y, a, e; lambdas = Float64[])
        @test_throws ArgumentError msb(y, [0, 1], e)
        @test_throws ArgumentError msb(y, a, [0.5, 0.5])
        @test_throws ArgumentError msb(y, a, [0.0, 0.5, 0.5, 0.6])
        @test_throws ArgumentError msb(y, a, [0.4, 0.5, 0.5, 1.0])
        @test_throws ArgumentError msb(y, [1, 1, 1, 1], e)
        @test_throws ArgumentError msb(y, [0, 2, 1, 0], e)
        @test_throws ArgumentError msb(y, a, e; level = 1.0)
        @test_throws ArgumentError msb(y, a, e; level = 0.0)

        df = DataFrame(Y = y, A = a, X = [1.0, 2.0, 3.0, 4.0])
        @test_throws ArgumentError msb(df, :MissingCol, :A, [:X])
        @test_throws ArgumentError msb(df, :Y, :A, [:MissingCov])
    end

    @testset "Rosenbaum Gamma bounds" begin
        # Positive matched-pair differences (with a tie and a zero difference)
        treated = [10.0, 12.0, 9.0, 15.0, 11.0, 14.0, 8.0, 13.0, 10.0, 16.0]
        control = [8.0,  10.0, 9.0, 11.0, 12.0, 10.0, 5.0, 9.0,  7.0,  10.0]
        # Differences: [2, 2, 0, 4, -1, 4, 3, 4, 3, 6] -> 9 non-zero differences
        # |d|: [2, 2, 4, 1, 4, 3, 4, 3, 6]
        # sorted |d|: [1, 2, 2, 3, 3, 4, 4, 4, 6]
        # midranks: 1->1, 2->2.5, 3->4.5, 4->7.0, 6->9.0
        # only d=-1 is negative (rank 1), so T+ = 45 - 1 = 44
        res = rgb(treated, control; gammas = [1.0, 1.25, 1.5, 2.0, 3.0])

        @test res.n_pairs == 10
        @test res.n_nonzero == 9
        @test res.t_plus ≈ 44.0 atol = 1e-12

        # Exact collapse at Γ = 1.0 to Wilcoxon signed-rank normal approximation
        g1 = res.bounds[1]
        @test g1.gamma == 1.0
        @test g1.p_lower == g1.p_upper
        @test g1.z_lower == g1.z_upper
        ranks = [2.5, 2.5, 7.0, 1.0, 7.0, 4.5, 7.0, 4.5, 9.0]
        expected_sd1 = sqrt(0.25 * sum(abs2, ranks))
        expected_z1 = (44.0 - 0.5 * sum(ranks)) / expected_sd1
        @test g1.z_upper ≈ expected_z1 atol = 1e-12
        @test g1.p_upper < 0.01
        @test res.tipping_gamma !== nothing
        @test res.tipping_gamma >= 1.25
        res_robust = rgb(treated, control; gammas = [1.0, 1.1])
        @test res_robust.tipping_gamma === nothing

        # Strict monotonicity in Γ
        for k in 1:(length(res.bounds) - 1)
            bk = res.bounds[k]
            bn = res.bounds[k + 1]
            @test bn.p_lower <= bk.p_lower <= bk.p_upper <= bn.p_upper
            @test bn.p_lower < bk.p_lower
            @test bk.p_upper < bn.p_upper
        end

        # Also check monotonicity when differences are negative (T+ < R1 / 2)
        res_neg = rgb(control, treated; gammas = [1.0, 1.5, 2.0, 3.0])
        @test res_neg.bounds[1].p_lower == res_neg.bounds[1].p_upper
        for k in 1:(length(res_neg.bounds) - 1)
            bk = res_neg.bounds[k]
            bn = res_neg.bounds[k + 1]
            @test bn.p_lower <= bk.p_lower <= bk.p_upper <= bn.p_upper
        end

        # All-zero differences edge case
        res_zero = rgb([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]; gammas = [1.0, 2.0])
        @test res_zero.n_nonzero == 0
        @test res_zero.t_plus == 0.0
        @test res_zero.bounds[1].p_lower == 0.5
        @test res_zero.bounds[1].p_upper == 0.5

        # Input validation
        @test_throws ArgumentError rgb([1.0, 2.0], [1.0, 2.0]; gammas = [0.8, 1.0])
        @test_throws ArgumentError rgb([1.0, 2.0], [1.0])
        @test_throws ArgumentError rgb(Float64[], Float64[])
        @test_throws ArgumentError rgb([1.0, NaN], [1.0, 2.0])
        @test_throws ArgumentError rgb([1.0, 2.0], [1.0, 2.0]; alpha = 1.2)
    end

    @testset "Manski partial-identification bounds" begin
        rng = StableRNG(9911)
        n = 1000
        # Confounded observational DGP with bounded outcomes Y ∈ [0, 10] and Y1 >= Y0
        u = rand(rng, n)
        a = Int.(rand(rng, n) .< (0.2 .+ 0.6 .* u))
        y0 = 2.0 .+ 4.0 .* u .+ rand(rng, n)        # in [2, 7]
        y1 = y0 .+ 1.0 .+ 1.5 .* u                 # in [3, 9.5], strictly Y1 >= Y0
        y = ifelse.(a .== 1, y1, y0)
        true_ate = mean(y1 .- y0)

        # No-assumption Manski (1990) bounds with known [0, 10] support
        m_none = mb(y, a; y_min = 0.0, y_max = 10.0, mtr = :none)
        @test m_none.width ≈ 10.0 atol = 1e-12
        @test m_none.lower <= 0.0 <= m_none.upper
        @test m_none.lower <= true_ate <= m_none.upper

        # Default y_min=minimum(y), y_max=maximum(y)
        m_default = mb(y, a)
        @test m_default.y_min == minimum(y)
        @test m_default.y_max == maximum(y)
        @test m_default.width ≈ (maximum(y) - minimum(y)) atol = 1e-12
        @test m_default.lower <= true_ate <= m_default.upper

        # Monotone treatment response: nonnegative (Y1 >= Y0, Manski 1997)
        m_pos = mb(y, a; y_min = 0.0, y_max = 10.0, mtr = :nonnegative)
        @test m_pos.lower == 0.0
        @test m_pos.upper ≈ m_none.upper atol = 1e-12
        @test m_pos.ey1_bounds.lower ≈ mean(y) atol = 1e-12
        @test m_pos.ey0_bounds.upper ≈ mean(y) atol = 1e-12
        @test m_pos.lower <= true_ate <= m_pos.upper
        @test m_pos.width < m_none.width

        # Monotone treatment response: nonpositive (Y1 <= Y0, Manski 1997)
        m_neg = mb(y, a; y_min = 0.0, y_max = 10.0, mtr = :nonpositive)
        @test m_neg.lower ≈ m_none.lower atol = 1e-12
        @test m_neg.upper == 0.0
        @test m_neg.ey1_bounds.upper ≈ mean(y) atol = 1e-12
        @test m_neg.ey0_bounds.lower ≈ mean(y) atol = 1e-12

        # Input validation
        @test_throws ArgumentError mb(y, a; y_min = 10.0, y_max = 0.0)
        @test_throws ArgumentError mb(y, a; y_min = 5.0, y_max = 10.0) # obs below y_min
        @test_throws ArgumentError mb([1.0, 2.0], [0])
        @test_throws ArgumentError mb(Float64[], Int[]; y_min = 0.0, y_max = 1.0)
        @test_throws ArgumentError mb(y, a; mtr = :invalid)
        @test_throws ArgumentError mb([1.0, 2.0], [1, 1])
    end
end
