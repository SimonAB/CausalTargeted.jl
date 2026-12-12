module PPIDoubleRobustTests
using CausalTargeted, Test, DataFrames, StableRNGs, LinearAlgebra

@testset "DR-VA-PPI external conditional score roots (S18–S20)" begin
    n = 120
    rng = StableRNG(2039)
    x = randn(rng, n)
    y = 0.7x + randn(rng, n)
    p = 0.5 .+ 0.2tanh.(x)
    r = rand(rng, n) .< p
    df = DataFrame(; x, y=ifelse.(r, y, missing), q=0.7x, f=y+randn(rng, n))
    spec = LongitudinalPPISpec(outcomes=[:y], predictions=[:f],
        target=LongitudinalLinearModel([Symbol[]]), observation=KnownObservation(reshape(p,n,1)))
    # Hand-calculated Hájek means and their uncorrected subject contributions.
    function root(v,w)
        root_mean = dot(w,v)/sum(w)
        root_mean, n .* w .* (v .- root_mean) ./ sum(w)
    end
    w = r ./ p
    θ, ic = root(y,w)
    qo, u = root(df.q,w)
    qf, v = root(df.q,ones(n))
    a, j = root(df.f,w)
    for method in (:va_ppi_f, :va_ppi_m)
        b, k = root(df.f,method === :va_ppi_f ? ones(n) : (.!r) ./ (1 .- p))
        corrected = ic - u + v
        W = dot(corrected,j-k) / sum(abs2,j-k)
        fit = run_dr_longitudinal_ppi(df, spec; conditional_means=[:q], method)
        @test only(fit.wov) ≈ θ
        @test only(fit.diagnostics.corrected_base) ≈ θ - qo + qf
        @test only(fit.augmentation) ≈ W
        @test only(fit.estimate) ≈ θ - qo + qf - W * (a-b)
        @test vec(fit.ic) ≈ corrected - W * (j-k)
        @test only(fit.se) ≈ norm(corrected - W * (j-k))/n
    end
    @test_throws ArgumentError run_dr_longitudinal_ppi(df, spec; conditional_means=[:y])
    @test_throws ArgumentError run_dr_longitudinal_ppi(df, spec; conditional_means=Symbol[])
    @test_throws ArgumentError run_dr_longitudinal_ppi(df, spec; conditional_means=[:q], method=:wov)
end
end
