using CausalTargeted
using DataFrames
using Distributions
using Random
using StableRNGs
using Statistics
using Test

function _simulate_seq_cont_2t(n::Int; rng::AbstractRNG)
    W = randn(rng, n)
    A1 = 0.5 .* W .+ randn(rng, n)
    L1 = 0.35 .* A1 .+ 0.25 .* W .+ 0.5 .* randn(rng, n)
    A2 = 0.4 .* L1 .+ 0.25 .* A1 .+ 0.2 .* W .+ randn(rng, n)
    Y = 1.0 .+ 0.6 .* A2 .+ 0.4 .* A1 .+ 0.3 .* L1 .+ 0.3 .* W .+ 0.6 .* randn(rng, n)
    return DataFrame(; W, A1, L1, A2, Y)
end

_oracle_seq_cont_2t(delta::Real) =
    1.0 + (0.4 + 0.3 * 0.35 + 0.6 * (1.0 + 0.4 * 0.35 + 0.25)) * Float64(delta)

function _simulate_seq_cont_3t(n::Int; rng::AbstractRNG)
    W = randn(rng, n)
    A1 = 0.4 .* W .+ randn(rng, n)
    L1 = 0.3 .* A1 .+ 0.2 .* W .+ 0.5 .* randn(rng, n)
    A2 = 0.35 .* L1 .+ 0.2 .* A1 .+ 0.15 .* W .+ randn(rng, n)
    L2 = 0.3 .* A2 .+ 0.2 .* L1 .+ 0.5 .* randn(rng, n)
    A3 = 0.35 .* L2 .+ 0.2 .* A2 .+ 0.1 .* W .+ randn(rng, n)
    Y = 0.5 .+ 0.5 .* A3 .+ 0.35 .* A2 .+ 0.25 .* A1 .+
        0.2 .* L2 .+ 0.15 .* L1 .+ 0.2 .* W .+ 0.6 .* randn(rng, n)
    return DataFrame(; W, A1, L1, A2, L2, A3, Y)
end

_oracle_seq_cont_3t(delta::Real) = 0.5 + 1.5515625 * Float64(delta)

function _draw_cat3(rng::AbstractRNG, s0::Real, s1::Real, s2::Real)
    m = max(s0, s1, s2)
    e0, e1, e2 = exp(s0 - m), exp(s1 - m), exp(s2 - m)
    tot = e0 + e1 + e2
    u = rand(rng) * tot
    u <= e0 && return "0"
    u <= e0 + e1 && return "1"
    return "2"
end

function _simulate_mixed_cont_cat(n::Int; rng::AbstractRNG)
    W = randn(rng, n)
    A1 = 0.5 .* W .+ randn(rng, n)
    L1 = 0.35 .* A1 .+ 0.2 .* W .+ 0.5 .* randn(rng, n)
    A2 = Vector{String}(undef, n)
    @inbounds for i in 1:n
        A2[i] = _draw_cat3(
            rng,
            0.0,
            0.2 + 0.3 * A1[i] + 0.3 * L1[i],
            -0.3 - 0.2 * A1[i] + 0.2 * W[i],
        )
    end
    Y = 0.5 .+ 0.5 .* A1 .+ 0.25 .* L1 .+ 0.3 .* W .+
        0.9 .* (A2 .== "1") .- 0.8 .* (A2 .== "2") .+ 0.5 .* randn(rng, n)
    return DataFrame(; W, A1, L1, A2, Y)
end

function _oracle_mixed_cont_cat(delta::Real; n_mc::Int = 100_000, rng = StableRNG(7701))
    W = randn(rng, n_mc)
    A1_d = 0.5 .* W .+ randn(rng, n_mc) .+ Float64(delta)
    L1_d = 0.35 .* A1_d .+ 0.2 .* W .+ 0.5 .* randn(rng, n_mc)
    y_acc = 0.0
    @inbounds for i in 1:n_mc
        a2_nat = _draw_cat3(
            rng,
            0.0,
            0.2 + 0.3 * A1_d[i] + 0.3 * L1_d[i],
            -0.3 - 0.2 * A1_d[i] + 0.2 * W[i],
        )
        a2_d = a2_nat == "2" ? "1" : a2_nat
        y_acc += 0.5 + 0.5 * A1_d[i] + 0.25 * L1_d[i] + 0.3 * W[i] +
            0.9 * (a2_d == "1") - 0.8 * (a2_d == "2")
    end
    return y_acc / n_mc
end

function _simulate_mixed_cat_cont(n::Int; rng::AbstractRNG)
    W = randn(rng, n)
    A1 = Vector{String}(undef, n)
    @inbounds for i in 1:n
        A1[i] = _draw_cat3(rng, 0.0, 0.3 * W[i], -0.2 - 0.25 * W[i])
    end
    L1 = 0.4 .* (A1 .== "1") .- 0.2 .* (A1 .== "2") .+ 0.3 .* W .+ 0.5 .* randn(rng, n)
    A2 = 0.4 .* L1 .+ 0.3 .* (A1 .== "1") .+ 0.2 .* W .+ randn(rng, n)
    Y = 0.8 .+ 0.6 .* A2 .+ 0.7 .* (A1 .== "1") .- 0.5 .* (A1 .== "2") .+
        0.25 .* L1 .+ 0.2 .* W .+ 0.5 .* randn(rng, n)
    return DataFrame(; W, A1, L1, A2, Y)
end

function _oracle_mixed_cat_cont(delta::Real; n_mc::Int = 100_000, rng = StableRNG(7702))
    W = randn(rng, n_mc)
    y_acc = 0.0
    @inbounds for i in 1:n_mc
        a1_nat = _draw_cat3(rng, 0.0, 0.3 * W[i], -0.2 - 0.25 * W[i])
        a1_d = a1_nat == "2" ? "1" : a1_nat
        l1_d = 0.4 * (a1_d == "1") - 0.2 * (a1_d == "2") + 0.3 * W[i] + 0.5 * randn(rng)
        a2_d = 0.4 * l1_d + 0.3 * (a1_d == "1") + 0.2 * W[i] + randn(rng) + Float64(delta)
        y_acc += 0.8 + 0.6 * a2_d + 0.7 * (a1_d == "1") - 0.5 * (a1_d == "2") +
            0.25 * l1_d + 0.2 * W[i]
    end
    return y_acc / n_mc
end

@testset "Continuous sequential LMTP EIF SE & CIs" begin
    @testset "2-timepoint recovery, EIF SE, truncation, and clamping contracts" begin
        df = _simulate_seq_cont_2t(600; rng = StableRNG(5101))
        delta = 0.35
        psi_true = _oracle_seq_cont_2t(delta)
        unclamped = additive_shift_policy(; scale = "raw", lower_q = 0.0, upper_q = 1.0)

        res = run_sequential_lmtp(
            df, [:A1, :A2], :Y;
            baseline = [:W],
            time_vary = [Symbol[], [:L1]],
            delta = delta,
            shift = unclamped,
            folds = 3,
            learners = (:glm, :mean),
            weight_truncation = false,
            rng = StableRNG(5102),
        )
        @test res.inference_status === :available
        @test res.density_ratio === :gaussian
        @test res.times == 2
        @test isfinite(res.estimate)
        @test abs(res.estimate - psi_true) < 0.25
        @test isfinite(res.se) && res.se > 0
        @test res.ci_lower < res.estimate < res.ci_upper
        @test length(res.ic) == nrow(df)
        @test all(isfinite, res.ic)
        @test res.se ≈ std(res.ic; corrected = true) / sqrt(nrow(df))
        z_crit = quantile(Normal(0, 1), 0.975)
        @test res.ci_lower ≈ res.estimate - z_crit * res.se
        @test res.ci_upper ≈ res.estimate + z_crit * res.se
        @test length(res.ratios) == 2
        @test res.ratio_diagnostics[1].history == [:W]
        @test res.ratio_diagnostics[2].history == [:W, :L1, :A1]
        @test res.ratio_diagnostics[1].mean ≈ 1.0 atol = 0.15
        @test res.ratio_diagnostics[2].mean ≈ 1.0 atol = 0.15

        # weight_truncation = true withholds SE/CIs with :truncated_weights
        res_trunc = run_sequential_lmtp(
            df, [:A1, :A2], :Y;
            baseline = [:W],
            time_vary = [Symbol[], [:L1]],
            delta = delta,
            shift = unclamped,
            folds = 3,
            learners = (:glm, :mean),
            weight_truncation = true,
            rng = StableRNG(5103),
        )
        @test res_trunc.inference_status === :truncated_weights
        @test isfinite(res_trunc.estimate)
        @test isnan(res_trunc.se) && isnan(res_trunc.ci_lower) && isnan(res_trunc.ci_upper)
        @test all(isnan, res_trunc.ic)

        # Quantile-clamped policy withholds SE/CIs even with weight_truncation = false
        clamped = additive_shift_policy(; scale = "raw", lower_q = 0.05, upper_q = 0.95)
        res_clamped = run_sequential_lmtp(
            df, [:A1, :A2], :Y;
            baseline = [:W],
            time_vary = [Symbol[], [:L1]],
            delta = delta,
            shift = clamped,
            folds = 3,
            learners = (:glm, :mean),
            weight_truncation = false,
            rng = StableRNG(5104),
        )
        @test res_clamped.inference_status === :unsupported_continuous_policy
        @test isfinite(res_clamped.estimate)
        @test isnan(res_clamped.se) && isnan(res_clamped.ci_lower) && isnan(res_clamped.ci_upper)
        @test all(isnan, res_clamped.ic)
    end

    @testset "3-timepoint recovery and finite EIF SE" begin
        df = _simulate_seq_cont_3t(600; rng = StableRNG(5201))
        delta = 0.30
        psi_true = _oracle_seq_cont_3t(delta)
        unclamped = additive_shift_policy(; scale = "raw", lower_q = 0.0, upper_q = 1.0)

        res = run_sequential_lmtp(
            df, [:A1, :A2, :A3], :Y;
            baseline = [:W],
            time_vary = [Symbol[], [:L1], [:L2]],
            delta = delta,
            shift = unclamped,
            folds = 3,
            learners = (:glm, :mean),
            weight_truncation = false,
            rng = StableRNG(5202),
        )
        @test res.times == 3
        @test res.inference_status === :available
        @test isfinite(res.estimate)
        @test abs(res.estimate - psi_true) < 0.25
        @test isfinite(res.se) && res.se > 0
        @test res.ci_lower < res.estimate < res.ci_upper
        @test res.se ≈ std(res.ic; corrected = true) / sqrt(nrow(df))
        @test length(res.ratios) == 3
        @test res.ratio_diagnostics[3].history == [:W, :L1, :L2, :A1, :A2]
    end

    @testset "Cumulative weight concentration diagnostics" begin
        df = _simulate_seq_cont_2t(600; rng = StableRNG(5301))
        unclamped = additive_shift_policy(; scale = "raw", lower_q = 0.0, upper_q = 1.0)

        res_mild = run_sequential_lmtp(
            df, [:A1, :A2], :Y;
            baseline = [:W],
            time_vary = [Symbol[], [:L1]],
            delta = 0.2,
            shift = unclamped,
            folds = 3,
            learners = (:glm, :mean),
            weight_truncation = false,
            rng = StableRNG(5302),
        )
        d_mild = res_mild.cumulative_weight_diagnostics
        w_mild = reduce((a, b) -> a .* b, res_mild.ratios)
        @test d_mild.concentrated === false
        @test d_mild.warning_reason === nothing
        @test d_mild.ess ≈ sum(w_mild)^2 / sum(abs2, w_mild)
        @test d_mild.ess_fraction ≈ d_mild.ess / nrow(df)
        @test d_mild.ess_fraction >= 0.25
        @test d_mild.max_weight ≈ maximum(w_mild)
        @test d_mild.max_squared_weight_share ≈ maximum(abs2, w_mild) / sum(abs2, w_mild)
        @test d_mild.max_squared_weight_share <= 0.25

        res_large = run_sequential_lmtp(
            df, [:A1, :A2], :Y;
            baseline = [:W],
            time_vary = [Symbol[], [:L1]],
            delta = 1.5,
            shift = unclamped,
            folds = 3,
            learners = (:glm, :mean),
            weight_truncation = false,
            rng = StableRNG(5303),
        )
        d_large = res_large.cumulative_weight_diagnostics
        w_large = reduce((a, b) -> a .* b, res_large.ratios)
        @test d_large.concentrated === true
        @test d_large.warning_reason isa String
        @test !isempty(d_large.warning_reason)
        @test d_large.ess ≈ sum(w_large)^2 / sum(abs2, w_large)
        @test d_large.ess_fraction ≈ d_large.ess / nrow(df)
        @test d_large.max_weight ≈ maximum(w_large)
        @test d_large.max_squared_weight_share ≈ maximum(abs2, w_large) / sum(abs2, w_large)
        @test d_large.ess_fraction < 0.25 || d_large.max_squared_weight_share > 0.25
    end

    if get(ENV, "UNIT_STRESS", "0") == "1"
        @testset "30-rep Monte Carlo 95% CI coverage (2- and 3-timepoint)" begin
            unclamped = additive_shift_policy(; scale = "raw", lower_q = 0.0, upper_q = 1.0)

            # 2-timepoint coverage
            delta2 = 0.25
            psi2 = _oracle_seq_cont_2t(delta2)
            covered2 = 0
            ests2 = Float64[]
            for rep in 1:30
                df = _simulate_seq_cont_2t(450; rng = StableRNG(6000 + rep))
                res = run_sequential_lmtp(
                    df, [:A1, :A2], :Y;
                    baseline = [:W],
                    time_vary = [Symbol[], [:L1]],
                    delta = delta2,
                    shift = unclamped,
                    folds = 3,
                    learners = (:glm, :mean),
                    weight_truncation = false,
                    rng = StableRNG(6100 + rep),
                )
                @test res.inference_status === :available
                @test isfinite(res.se) && res.se > 0
                push!(ests2, res.estimate)
                covered2 += Int(res.ci_lower <= psi2 <= res.ci_upper)
            end
            cov2 = covered2 / 30
            @test 0.85 <= cov2 <= 1.0
            @test abs(mean(ests2) - psi2) < 0.12

            # 3-timepoint coverage
            delta3 = 0.20
            psi3 = _oracle_seq_cont_3t(delta3)
            covered3 = 0
            ests3 = Float64[]
            for rep in 1:30
                df = _simulate_seq_cont_3t(450; rng = StableRNG(6200 + rep))
                res = run_sequential_lmtp(
                    df, [:A1, :A2, :A3], :Y;
                    baseline = [:W],
                    time_vary = [Symbol[], [:L1], [:L2]],
                    delta = delta3,
                    shift = unclamped,
                    folds = 3,
                    learners = (:glm, :mean),
                    weight_truncation = false,
                    rng = StableRNG(6300 + rep),
                )
                @test res.inference_status === :available
                @test isfinite(res.se) && res.se > 0
                push!(ests3, res.estimate)
                covered3 += Int(res.ci_lower <= psi3 <= res.ci_upper)
            end
            cov3 = covered3 / 30
            @test 0.85 <= cov3 <= 1.0
            @test abs(mean(ests3) - psi3) < 0.12
        end
    else
        @info "Skipping sequential LMTP 30-rep Monte Carlo coverage (set UNIT_STRESS=1)"
    end
end

@testset "Mixed continuous + categorical sequential LMTP" begin
    unclamped = additive_shift_policy(; scale = "raw", lower_q = 0.0, upper_q = 1.0)
    recode = discrete_recode_policy(Dict("2" => "1"); levels = ["0", "1", "2"])

    @testset "Continuous A1 + categorical A2" begin
        delta = 0.35
        oracle = _oracle_mixed_cont_cat(delta)
        df = _simulate_mixed_cont_cat(700; rng = StableRNG(7101))

        est = SequentialPolicy(
            [:A1, :A2], :Y, [:W];
            time_vary = [Symbol[], [:L1]],
            policies = [unclamped, recode],
        )
        @test length(est.policies) == 2

        res = run_sequential_lmtp(
            df, est;
            delta = delta,
            folds = 3,
            learners = (:glm, :mean),
            learners_trt = (:logistic, :mean),
            weight_truncation = false,
            rng = StableRNG(7102),
        )
        @test res.density_ratio === :mixed
        @test res.inference_status === :available
        @test res.positivity.ok
        @test isfinite(res.estimate)
        @test abs(res.estimate - oracle) < 0.25
        @test isfinite(res.se) && res.se > 0
        @test res.ci_lower < res.estimate < res.ci_upper
        @test res.se ≈ std(res.ic; corrected = true) / sqrt(nrow(df))
        @test res.ratio_diagnostics[1].history == [:W]
        @test res.ratio_diagnostics[2].history == [:W, :L1, :A1]

        res_trunc = run_sequential_lmtp(
            df, est;
            delta = delta,
            folds = 3,
            learners = (:glm, :mean),
            weight_truncation = true,
            rng = StableRNG(7103),
        )
        @test res_trunc.inference_status === :truncated_weights
        @test isnan(res_trunc.se) && isnan(res_trunc.ci_lower) && isnan(res_trunc.ci_upper)
    end

    @testset "Categorical A1 + continuous A2" begin
        delta = 0.35
        oracle = _oracle_mixed_cat_cont(delta)
        df = _simulate_mixed_cat_cont(700; rng = StableRNG(7201))

        res = run_sequential_lmtp(
            df, [:A1, :A2], :Y;
            baseline = [:W],
            time_vary = [Symbol[], [:L1]],
            delta = delta,
            policies = [recode, unclamped],
            folds = 3,
            learners = (:glm, :mean),
            learners_trt = (:logistic, :mean),
            weight_truncation = false,
            rng = StableRNG(7202),
        )
        @test res.density_ratio === :mixed
        @test res.inference_status === :available
        @test res.positivity.ok
        @test isfinite(res.estimate)
        @test abs(res.estimate - oracle) < 0.25
        @test isfinite(res.se) && res.se > 0
        @test res.ci_lower < res.estimate < res.ci_upper
    end

    @testset "Mixed positivity violation gates inference" begin
        df = _simulate_mixed_cont_cat(200; rng = StableRNG(7301))
        bad_policy = discrete_static_policy("99"; levels = ["0", "1", "2", "99"])
        res = run_sequential_lmtp(
            df, [:A1, :A2], :Y;
            baseline = [:W],
            time_vary = [Symbol[], [:L1]],
            delta = 0.25,
            policies = [unclamped, bad_policy],
            folds = 2,
            learners = (:glm, :mean),
            weight_truncation = false,
            rng = StableRNG(7302),
        )
        @test res.inference_status === :positivity_violation
        @test !res.positivity.ok
        @test isnan(res.se) && isnan(res.ci_lower) && isnan(res.ci_upper)
    end
end
