module LongitudinalPPIValidation

using CausalTargeted, DataFrames, LinearAlgebra, StableRNGs, Statistics, Test
using Distributions: Normal, cdf, Binomial, quantile

# Independent checks for Li, Chen & Wu (2026), §§3–4 and supplement S3.7.
# https://arxiv.org/html/2612.15781v1
# No production mask construction, projection or variance code in the oracle.
const outcomes = [:y1, :y2, :y3]
const predictions = [:f1, :f2, :f3]

function panel(y, f, r)
    df = DataFrame()
    for t in axes(y, 2)
        df[!, outcomes[t]] = ifelse.(r[:, t], y[:, t], missing)
        df[!, predictions[t]] = f[:, t]
    end
    return df
end

# The root of a weighted mean equation is a ratio. Differentiate the ratio
# subject by subject with probabilities held known. All n rows enter the IF.
function ratio(y, weights)
    μ = vec(sum(y .* weights; dims=1) ./ sum(weights; dims=1))
    return μ, weights .* (y .- μ') ./ mean(weights; dims=1)
end

function singleton_oracle(y, f, r, p, method)
    n = size(y, 1)
    θ, B = ratio(y, r ./ p)
    γ₁, G₁ = ratio(f, r ./ p)
    γ₂, G₂ = ratio(f, method === :va_ppi_f ? ones(size(r)) : (.!r) ./ (1 .- p))
    D = G₁ - G₂
    # Ordinary multivariate least squares on the IFs, independent of the
    # production Gram eigendecomposition. This fixture has full column rank.
    W = (D \ B)'
    ic = B - D * W'
    return (; θ, Δ=γ₁-γ₂, W, estimate=θ-W*(γ₁-γ₂), ic, covariance=ic'*ic/n^2)
end

@testset "VA-PPI known-probability singleton oracle" begin
    rng = StableRNG(713)
    r = repeat([Bool((i >> j) & 1) for i in 0:7, j in 0:2], 4, 1)
    n = size(r, 1)
    x = randn(rng, n)
    y = randn(rng, n, 3) .+ x
    f = randn(rng, n, 3) .+ 0.6 .* x
    p = hcat(fill(0.4, n), 0.35 .+ 0.25 .* r[:, 1], 0.7 .- 0.3 .* r[:, 2])
    df = panel(y, f, r)
    original = deepcopy(df)
    spec = LongitudinalPPISpec(; outcomes, predictions, target=VisitMeans(),
                                observation=KnownObservation(p), provenance=:synthetic)
    for method in (:va_ppi_f, :va_ppi_m)
        ref = singleton_oracle(y, f, r, p, method)
        fit = run_longitudinal_ppi(df, spec; method)
        @test fit.wov ≈ ref.θ atol=1e-10
        @test fit.contrasts ≈ ref.Δ atol=1e-10
        @test fit.augmentation ≈ ref.W atol=1e-10
        @test fit.estimate ≈ ref.estimate atol=1e-10
        @test fit.ic ≈ ref.ic atol=1e-10
        @test fit.covariance ≈ ref.covariance atol=1e-10
        @test fit.diagnostics.rank == 3
        changed = LongitudinalPPISpec(; outcomes, predictions, target=VisitMeanChange(1, 3),
                                      observation=KnownObservation(p), provenance=:synthetic)
        diff = run_longitudinal_ppi(df, changed; method)
        c = [-1.0, 0.0, 1.0]
        @test only(diff.estimate) ≈ dot(c, ref.estimate) atol=1e-10
        @test only(diff.covariance) ≈ dot(c, ref.covariance * c) atol=1e-10
    end
    @test isequal(df, original)
end

# Table 2 and S5.3, scaled down to three visits with baseline always observed.
# Enumerate scalar slope contributions and bisect the monotone score (S32).
# Inadmissible ≠ (0,0): both entries are predicted, with *unit* weight.
function slope_oracle(y, f, r, p, rule, group)
    slopes, weights = Float64[], Float64[]
    for (a, b) in ((1, 2), (1, 3), (2, 3)), i in axes(y, 1)
        keep = rule == :special ? (a == 1, false) : rule
        inadmissible = a == 1 && !keep[1]
        w = 1.0
        if !inadmissible
            for (j, t) in enumerate((a, b))
                if group == :observed || keep[j]
                    w *= r[i,t] / p[i,t]
                elseif group == :va_ppi_m
                    w *= !r[i,t] / (1 - p[i,t])
                end
            end
        end
        iszero(w) && continue
        ya = !inadmissible && keep[1] ? y[i,a] : f[i,a]
        yb = !inadmissible && keep[2] ? y[i,b] : f[i,b]
        push!(slopes, (yb - ya)/(b - a))
        push!(weights, w)
    end
    lo, hi = extrema(slopes)
    for _ in 1:60
        mid = (lo + hi)/2
        score = sum(w * (2cdf(Normal(), (s - mid)/0.75) - 1)
                    for (s, w) in zip(slopes, weights))
        score > 0 ? (lo = mid) : (hi = mid)
    end
    return (lo + hi)/2
end

@testset "Non-contiguous pairs, intermittent return and structural baseline" begin
    rng = StableRNG(91)
    r = repeat(Bool[1 0 0; 1 0 1; 1 1 0; 1 1 1], 12, 1)
    n = size(r, 1)
    y, f = randn(rng, n, 3), randn(rng, n, 3)
    p = hcat(ones(n), fill(0.45, n), 0.3 .+ 0.5 .* r[:,2])
    df = panel(y, f, r)
    spec = LongitudinalPPISpec(; outcomes, predictions, structurally_observed=[1],
            target=PairwiseSlope(Symbol[]; bandwidth=0.75), visit_sets=:pairwise,
            observation=KnownObservation(p), provenance=:synthetic)
    rules = ((true, false), (false, true), (false, false), :special)
    for method in (:va_ppi_f, :va_ppi_m)
        fit = run_longitudinal_ppi(df, spec; method)
        @test only(fit.wov) ≈ slope_oracle(y, f, r, p, (true, true), :observed) atol=1e-7
        expected = [slope_oracle(y, f, r, p, rule, :observed) -
                    slope_oracle(y, f, r, p, rule, method) for rule in rules]
        @test sort(fit.contrasts) ≈ sort(expected) atol=1e-7
        corrected = run_longitudinal_ppi(df, spec; method, correction=:df)
        @test corrected.covariance ≈ (n / (n - 1)) .* fit.covariance
    end
end

# Supplement S3.7. Upweight a whole subject, refitting each observation
# regression and all reference equations. Hold W at its original estimate
# because the population contrast vanishes. The O(1/n) derivative of WΔ
# attributable to estimating W does not enter the first-order sandwich.
function perturbed_estimate(df, spec, method, W, i, ε)
    weights = ones(nrow(df))
    weights[i] += ε
    roots = CausalTargeted._ppi_roots(df, spec, method, :none; case_weights=weights)
    Δ = reduce(vcat, [r.observed.estimate - r.reference.estimate for r in roots.refs])
    return roots.base.estimate - W * Δ
end

@testset "Subject perturbations refit history-dependent observation probabilities" begin
    rng = StableRNG(1702)
    n = 144
    x = randn(rng, n)
    y = x .+ randn(rng, n, 3)
    f = 0.3 .* x .+ randn(rng, n, 3)
    r = rand(rng, n, 3) .< 0.6
    df = panel(y, f, r)
    df.x = x
    df.previous = ifelse.(r[:,2], y[:,2], 0.0)
    df.seen = Float64.(r[:,2])
    obs = LogisticObservation([[:x], [:x], [:x, :seen, :previous]])
    spec = LongitudinalPPISpec(; outcomes, predictions, observation=obs, provenance=:synthetic,
                                target=LongitudinalLinearModel([[:x], [:x], [:x]]))
    for method in (:va_ppi_f, :va_ppi_m)
        fit = run_longitudinal_ppi(df, spec; method)
        @test vec(sum(fit.ic; dims=1)) ≈ zeros(2) atol=1e-6
        for i in (1, 14, 57, n)
            δ = 1e-4
            plus = perturbed_estimate(df, spec, method, fit.augmentation, i, δ)
            minus = perturbed_estimate(df, spec, method, fit.augmentation, i, -δ)
            @test n .* (plus - minus) ./ (2δ) ≈ fit.ic[i,:] atol=1e-6 rtol=1e-6
        end
    end
end

# Optional package alarm, separate from the held-out paper-scale MC harness.
if get(ENV, "UNIT_STRESS", get(ENV, "CT_UNIT_STRESS", "")) == "1"
    @testset "Longitudinal PPI coverage regression alarm" begin
        repetitions, n = 200, 800
        cutoff = Int(quantile(Binomial(repetitions, 0.95), 0.001))
        for method in (:va_ppi_f, :va_ppi_m)
            covered = 0
            for seed in 1:repetitions
                rng = StableRNG(853_000 + seed)
                x = randn(rng, n)
                y = x .+ randn(rng, n, 3)
                f = 0.7 .* x .+ 0.25 .* randn(rng, n, 3)
                p = repeat(0.5 .+ 0.2 .* tanh.(x), 1, 3)
                df = panel(y, f, rand(rng, n, 3) .< p)
                spec = LongitudinalPPISpec(; outcomes, predictions, target=VisitMeans(),
                        observation=KnownObservation(p), provenance=:synthetic)
                fit = run_longitudinal_ppi(df, spec; method)
                @test isfinite(fit.se[1]) && fit.se[1] > 0
                covered += fit.ci_lower[1] <= 0 <= fit.ci_upper[1]
            end
            @test covered >= cutoff
        end
    end
end

end
