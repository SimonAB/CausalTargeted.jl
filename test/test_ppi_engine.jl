module PPIEngineTests
using Test, CausalTargeted, DataFrames, Statistics, LinearAlgebra
using StableRNGs

@testset "A constant auxiliary score cannot augment a marginal mean" begin
    n = 1000
    p = range(0.25, 0.85; length=n)
    recorded = rand(StableRNG(101), n) .< p
    df = DataFrame(y=ifelse.(recorded, collect(p), missing), f=fill(0.7,n), p=p)
    spec = LongitudinalPPISpec(outcomes=[:y], predictions=[:f],
                               observation=KnownObservation([:p]))
    base = run_longitudinal_ppi(df, spec; method=:wov)
    for method in (:va_ppi_f, :va_ppi_m)
        fit = run_longitudinal_ppi(df, spec; method)
        @test fit.diagnostics.rank == 0
        @test fit.diagnostics.null_columns == [1]
        @test fit.estimate == base.estimate
        @test fit.se == base.se
    end
end

@testset "Visit-set support and input validation" begin
    y = [:a, :b]
    df = DataFrame(a=repeat([0.,1.], 6), b=repeat([missing,0.,1.],4),
                   f=fill(0.2,12), g=fill(0.7,12))
    original = deepcopy(df)
    p = [ones(12) fill(0.6,12)]
    make(; obs=KnownObservation(p), ys=y, kwargs...) = LongitudinalPPISpec(;
        outcomes=ys, predictions=[:f,:g], observation=obs, structurally_observed=[1], kwargs...)
    fit = run_longitudinal_ppi(df, make())
    @test fit.estimate ≈ [0.5,0.5]
    @test fit.diagnostics.support[2].contributing == 8
    @test fit.diagnostics.support[2].effective_n ≈ 8
    @test isequal(original, df)
    @test run_longitudinal_ppi(reverse(df), make()).estimate ≈ fit.estimate
    @test_throws ArgumentError make(times=[1,1])
    @test_throws ArgumentError make(ys=[:a,:a])
    @test_throws ArgumentError make(target=VisitMeanChange(1,1))
    @test_throws ArgumentError make(visit_sets=[[1],[1,2]])
    @test_throws ArgumentError make(provenance=:insample)
    @test_throws ArgumentError make(target=PairwiseSlope(;bandwidth=0))
    @test_throws ArgumentError run_longitudinal_ppi(df, make(); method=:other)
    @test_throws ArgumentError run_longitudinal_ppi(df, make(); level=1)
    @test_throws ArgumentError run_longitudinal_ppi(df, make(obs=KnownObservation(ones(12,2))))
    @test_throws ArgumentError run_longitudinal_ppi(df, make(obs=KnownObservation(fill(0.5,12,2))))
    @test_throws ArgumentError run_longitudinal_ppi(df, make(obs=LogisticObservation([Symbol[],[:b]])))
    @test_throws ArgumentError run_longitudinal_ppi(df, make(masks=[[1]]))
    @test_throws ArgumentError run_longitudinal_ppi(df, make(target=PairwiseSlope()); correction=:md)
    @test_throws ArgumentError run_longitudinal_ppi(transform(df, :b => ByRow(ismissing) => :seen),
        make(obs=LogisticObservation([Symbol[],[:seen]])))
    bad = copy(df)
    bad.b .= missing
    @test_throws ArgumentError run_longitudinal_ppi(bad, make())
    bad = copy(df)
    bad.g[1] = NaN
    @test_throws ArgumentError run_longitudinal_ppi(bad, make())
    @test run_longitudinal_ppi(bad, make(); method=:wov).estimate ≈ fit.wov
    @test run_longitudinal_ppi(df, make(masks=:minimal)).estimate ≈ fit.estimate

    full = dropmissing(df)
    all_seen = LongitudinalPPISpec(; outcomes=y, structurally_observed=[1,2],
                                    observation=KnownObservation(ones(8,2)))
    @test run_longitudinal_ppi(full, all_seen).estimate ≈ [mean(full.a),mean(full.b)]
    @test run_longitudinal_ppi(full, all_seen).diagnostics.rank == 0
    @test run_longitudinal_ppi(full, all_seen; correction=:md).ic ≈
          run_longitudinal_ppi(full, all_seen).ic .* (8/7)
end
end
