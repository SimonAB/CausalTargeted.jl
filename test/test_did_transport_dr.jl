using CausalTargeted
using DataFrames
using Distributions
using LinearAlgebra
using Random
using StableRNGs
using Statistics
using Test

@inline _dr_test_expit(x::Real) = x >= 0 ? inv(1 + exp(-x)) : exp(x) / (1 + exp(x))

function _simulate_conditional_did_2x2(n::Int; τ::Float64 = 1.25, rng = StableRNG(2026))
    X1 = randn(rng, n)
    X2 = randn(rng, n)
    p = _dr_test_expit.(-0.3 .+ 0.9 .* X1 .- 0.5 .* X2)
    G = [rand(rng) < p[i] ? 1.0 : 0.0 for i in 1:n]
    α = randn(rng, n)
    trend = 1.5 .+ 2.0 .* X1 .- 1.2 .* X2

    rows = Vector{NamedTuple}(undef, 2n)
    k = 0
    for t in 0:1
        ε = 0.5 .* randn(rng, n)
        Y = α .+ 0.8 .* X1 .+ t .* trend .+ (t == 1 ? τ .* G : zeros(n)) .+ ε
        for i in 1:n
            k += 1
            rows[k] = (unit = i, time = t, treat = G[i], Y = Y[i], X1 = X1[i], X2 = X2[i])
        end
    end
    return DataFrame(rows), τ
end

function _simulate_conditional_did_staggered(
    n::Int;
    τ_early::Float64 = 1.0,
    τ_late::Float64 = 0.5,
    rng = StableRNG(707),
)
    X1 = randn(rng, n)
    # Cohort assignment strongly depends on X1
    cohort = Vector{String}(undef, n)
    for i in 1:n
        u = rand(rng)
        p_early = _dr_test_expit(-0.5 + 0.9 * X1[i]) * 0.65
        p_late = _dr_test_expit(-0.3 + 0.4 * X1[i]) * (1.0 - p_early) * 0.6
        if u < p_early
            cohort[i] = "early"
        elseif u < p_early + p_late
            cohort[i] = "late"
        else
            cohort[i] = "never"
        end
    end
    treat_time = Dict("never" => 5, "early" => 2, "late" => 3)
    τ_map = Dict("never" => 0.0, "early" => τ_early, "late" => τ_late)
    α = randn(rng, n)
    λ = [0.0, 0.4, 0.9, 1.5]

    rows = Vector{NamedTuple}(undef, 4n)
    k = 0
    for t in 1:4
        ε = 0.4 .* randn(rng, n)
        for i in 1:n
            Dit = t >= treat_time[cohort[i]] ? 1.0 : 0.0
            Yit = α[i] + λ[t] * (1.0 + 1.5 * X1[i]) + τ_map[cohort[i]] * Dit + ε[i]
            k += 1
            rows[k] = (unit = i, time = t, cohort = cohort[i], treat = Dit, Y = Yit, X1 = X1[i])
        end
    end
    return DataFrame(rows), (att_early = τ_early, att_late = τ_late, att_aggregate = (τ_early + τ_late) / 2)
end

function _simulate_transport_shift(n::Int; rng = StableRNG(909))
    X1 = randn(rng, n)
    X2 = randn(rng, n)
    p_S = _dr_test_expit.(-0.3 .+ 1.2 .* X1 .- 0.6 .* X2)
    S = [rand(rng) < p_S[i] ? "target" : "source" for i in 1:n]

    A = Vector{Int}(undef, n)
    Y = Vector{Float64}(undef, n)
    cate = 1.0 .+ 1.5 .* X1
    for i in 1:n
        p_a = _dr_test_expit(0.2 - 0.8 * X1[i] + 0.4 * X2[i])
        A[i] = rand(rng) < p_a ? 1 : 0
        Y[i] = 1.0 + 0.8 * X1[i] - 0.5 * X2[i] + A[i] * cate[i] + 0.5 * randn(rng)
    end
    df = DataFrame(S = S, A = A, Y = Y, X1 = X1, X2 = X2)
    target_ate_sample = mean(cate[S .== "target"])
    return df, target_ate_sample
end

@testset "Backward compatibility of unconditional DiD" begin
    df2, truth2 = CausalTargeted.simulate_did_2x2(160; τ = 1.1, rng = StableRNG(101))
    r_default = run_did_2x2(df2)
    r_empty = run_did_2x2(df2; covariates = Symbol[])
    @test keys(r_default) == (:att, :se, :ci_lower, :ci_upper, :n_treated, :n_control)
    @test r_default == r_empty
    @test abs(r_default.att - truth2.att) < 0.25

    dfs, _ = CausalTargeted.simulate_did_staggered(120; rng = StableRNG(102))
    s_default = run_did_staggered(dfs)
    s_empty = run_did_staggered(dfs; covariates = Symbol[])
    @test Set(names(s_default)) == Set(["cohort", "time", "att", "se", "n_treated", "n_control"])
    @test s_default == s_empty
    @test aggregate_did(s_default).se ≈ aggregate_did(s_empty).se
end

@testset "Covariate-conditional DR-DiD (Sant'Anna & Zhao 2020)" begin
    df, τ_true = _simulate_conditional_did_2x2(800; τ = 1.25, rng = StableRNG(202))

    # Unconditional DiD is biased when trends depend on imbalanced covariates
    uncond = run_did_2x2(df)
    @test abs(uncond.att - τ_true) > 0.60

    # DR-DiD recovers truth and returns full EIF diagnostics
    dr = run_did_2x2(df; covariates = [:X1, :X2])
    @test dr.method === :dr_did
    @test dr.estimate == dr.att
    @test dr.n_treated + dr.n_control == 800
    @test length(dr.ic) == 800
    @test abs(mean(dr.ic)) < 1e-10
    @test dr.se ≈ sqrt(sum(abs2, dr.ic) / 800^2)
    @test abs(dr.att - τ_true) < 0.15
    @test dr.ci_lower < τ_true < dr.ci_upper

    dr90 = run_did_2x2(df; covariates = [:X1, :X2], level = 0.90)
    @test (dr90.ci_upper - dr90.ci_lower) < (dr.ci_upper - dr.ci_lower)

    @testset "DR-DiD double robustness under single-model misspecification" begin
        rng_dr = StableRNG(303)
        n = 1200
        X1 = randn(rng_dr, n)
        # Outcome linear in X1, propensity nonlinear in X1^2 (propensity misspecified, outcome exact)
        p_nl = _dr_test_expit.(-0.8 .+ 0.7 .* (X1 .^ 2))
        G1 = [rand(rng_dr) < p_nl[i] ? 1.0 : 0.0 for i in 1:n]
        y0 = randn(rng_dr, n)
        y1 = y0 .+ 1.0 .+ 1.8 .* X1 .+ 1.4 .* G1 .+ 0.4 .* randn(rng_dr, n)
        df_or = vcat(
            DataFrame(unit = 1:n, time = 0, treat = G1, Y = y0, X1 = X1),
            DataFrame(unit = 1:n, time = 1, treat = G1, Y = y1, X1 = X1),
        )
        res_or = run_did_2x2(df_or; covariates = [:X1])
        @test abs(res_or.att - 1.4) < 0.12

        # Propensity exact linear logit in X1, outcome nonlinear in X1^2 (outcome misspecified, propensity exact)
        p_lin = _dr_test_expit.(-0.2 .+ 0.8 .* X1)
        G2 = [rand(rng_dr) < p_lin[i] ? 1.0 : 0.0 for i in 1:n]
        y0_2 = randn(rng_dr, n)
        y1_2 = y0_2 .+ 0.5 .+ 1.5 .* (X1 .^ 2) .+ 1.4 .* G2 .+ 0.4 .* randn(rng_dr, n)
        df_ipw = vcat(
            DataFrame(unit = 1:n, time = 0, treat = G2, Y = y0_2, X1 = X1),
            DataFrame(unit = 1:n, time = 1, treat = G2, Y = y1_2, X1 = X1),
        )
        res_ipw = run_did_2x2(df_ipw; covariates = [:X1])
        @test abs(res_ipw.att - 1.4) < 0.18
        @test res_ipw.ci_lower < 1.4 < res_ipw.ci_upper
    end

    @testset "DR-DiD nominal 95% CI coverage" begin
        n_rep = 200
        ests = Vector{Float64}(undef, n_rep)
        ses = Vector{Float64}(undef, n_rep)
        covered = 0
        for r in 1:n_rep
            dfr, _ = _simulate_conditional_did_2x2(400; τ = 1.25, rng = StableRNG(10_000 + r))
            res = run_did_2x2(dfr; covariates = [:X1, :X2])
            ests[r] = res.att
            ses[r] = res.se
            covered += Int(res.ci_lower <= 1.25 <= res.ci_upper)
        end
        cov = covered / n_rep
        @test abs(mean(ests) - 1.25) < 0.05
        @test 0.90 <= cov <= 0.99
        @test 0.80 <= mean(ses) / std(ests) <= 1.25
    end
end

@testset "Staggered DR-DiD (Callaway & Sant'Anna 2021)" begin
    df, truth = _simulate_conditional_did_staggered(600; rng = StableRNG(404))
    uncond = run_did_staggered(df)
    dr_stag = run_did_staggered(df; covariates = [:X1])

    @test all(==(:dr_did), dr_stag.method)
    @test all(isfinite, dr_stag.ci_lower)
    @test all(isfinite, dr_stag.ci_upper)

    early_dr = mean(r.att for r in eachrow(dr_stag) if r.cohort == "early")
    late_dr = mean(r.att for r in eachrow(dr_stag) if r.cohort == "late")
    early_uncond = mean(r.att for r in eachrow(uncond) if r.cohort == "early")
    @test abs(early_uncond - truth.att_early) > 0.35
    @test abs(early_dr - truth.att_early) < 0.20
    @test abs(late_dr - truth.att_late) < 0.20

    agg = aggregate_did(dr_stag)
    @test agg.covariance_status === :available
    @test diag(agg.covariance) ≈ dr_stag.se .^ 2
    @test abs(agg.att - truth.att_aggregate) < 0.18
    @test agg.se > 0.01

    # Not-yet-treated controls without any never-treated cohort
    df_nyt = filter(r -> r.cohort != "never", df)
    res_nyt = run_did_staggered(df_nyt; covariates = [:X1], control_group = :not_yet_treated)
    @test nrow(res_nyt) >= 1
    @test all(r -> r.cohort == "early" && r.time < 3, eachrow(res_nyt))
    @test abs(res_nyt.att[1] - truth.att_early) < 0.25
end

@testset "Doubly robust transportability (Dahabreh et al. 2020)" begin
    df, target_ate_sample = _simulate_transport_shift(1500; rng = StableRNG(505))

    # Source ATE is severely biased for the shifted target population
    src = df[df.S .== "source", :]
    naive_src_ate = mean(src[src.A .== 1, :Y]) - mean(src[src.A .== 0, :Y])
    @test abs(naive_src_ate - target_ate_sample) > 0.80

    res = CausalTargeted.run_transport_dr(
        df, :Y, :A, [:X1, :X2], :S;
        target_domain = "target",
    )
    @test res.method === :transport_dr
    @test res.estimate == res.ate
    @test res.n == 1500
    @test res.n_source + res.n_target == 1500
    @test length(res.ic) == 1500
    @test abs(mean(res.ic)) < 1e-10
    @test res.se ≈ sqrt(sum(abs2, res.ic) / 1500^2)
    @test abs(res.estimate - target_ate_sample) < 0.15
    @test res.ci_lower < target_ate_sample < res.ci_upper

    # Missing Y and A in target domain rows are ignored and give identical estimates
    df_miss = copy(df)
    df_miss.Y = Vector{Union{Missing, Float64}}(df_miss.Y)
    df_miss.A = Vector{Union{Missing, Int}}(df_miss.A)
    tgt_mask = df_miss.S .== "target"
    df_miss.Y[tgt_mask] .= missing
    df_miss.A[tgt_mask] .= missing
    res_miss = CausalTargeted.run_transport_dr(
        df_miss, :Y, :A, [:X1, :X2], :S;
        target_domain = "target",
    )
    @test res_miss.estimate ≈ res.estimate
    @test res_miss.se ≈ res.se
    @test res_miss.ic ≈ res.ic

    # Non-default domain, treatment, and control values
    df_sym = copy(df)
    df_sym.S = [s == "target" ? :tgt : :src for s in df.S]
    df_sym.A = [a == 1 ? "trt" : "ctrl" for a in df.A]
    res_sym = CausalTargeted.run_transport_dr(
        df_sym, :Y, :A, [:X1, :X2], :S;
        target_domain = :tgt, treat_val = "trt", control_val = "ctrl",
    )
    @test res_sym.estimate ≈ res.estimate
    @test res_sym.se ≈ res.se

    # Argument validation
    @test_throws ArgumentError CausalTargeted.run_transport_dr(
        df, :Y, :A, [:X1, :missing_cov], :S; target_domain = "target",
    )
    @test_throws ArgumentError CausalTargeted.run_transport_dr(
        df, :Y, :A, [:X1], :S; target_domain = "absent_domain",
    )
    @test_throws ArgumentError CausalTargeted.run_transport_dr(
        df, :Y, :A, [:X1], :S; target_domain = "target", level = 1.5,
    )

    @testset "Transport DR nominal 95% CI coverage" begin
        # Compute high-precision population target ATE E[1 + 1.5*X1 | S=1]
        rng_pop = StableRNG(99_999)
        X1_pop = randn(rng_pop, 200_000)
        X2_pop = randn(rng_pop, 200_000)
        w_pop = _dr_test_expit.(-0.3 .+ 1.2 .* X1_pop .- 0.6 .* X2_pop)
        tau_pop = sum(w_pop .* (1.0 .+ 1.5 .* X1_pop)) / sum(w_pop)

        n_rep = 200
        ests = Vector{Float64}(undef, n_rep)
        covered = 0
        for r in 1:n_rep
            dfr, _ = _simulate_transport_shift(600; rng = StableRNG(20_000 + r))
            resr = CausalTargeted.run_transport_dr(
                dfr, :Y, :A, [:X1, :X2], :S;
                target_domain = "target",
            )
            ests[r] = resr.estimate
            covered += Int(resr.ci_lower <= tau_pop <= resr.ci_upper)
        end
        @test abs(mean(ests) - tau_pop) < 0.05
        @test 0.90 <= covered / n_rep <= 0.99
    end
end
