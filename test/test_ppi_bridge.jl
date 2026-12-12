module PPISurveillanceTests
using Test
include(joinpath(@__DIR__, "..", "examples", "ppi_surveillance.jl"))

@testset "CDM panel to intermittent reference measurements" begin
    survey = ppi_surveillance(600)
    (; data, mask, outcomes, oracle, predictions, probabilities) = survey
    @test mask.columns == outcomes
    @test mask.time_indexed
    @test first(survey.times) == 0
    @test all(mask.observed[:, 1])
    @test all(isone, data.p1)
    @test any(.!mask.observed[:, 2] .& mask.observed[:, 3])
    @test survey.truth ≈ [0.20, 0.314, 0.37328, 0.4041056, 0.420134912]
    @test !hasproperty(data, :infection)
    for j in eachindex(outcomes)
        y = data[!, outcomes[j]]
        @test .!ismissing.(y) == mask.observed[:, j]
        @test isequal(y, apply_observation_mask(oracle[:, j], mask.observed[:, j]))
        @test all(isfinite, data[!, predictions[j]])
        if j > 1
            # Reconstruct from the available records alone, never the oracle.
            positive = isequal.(data[!, outcomes[j - 1]], 1.0)
            p = 1 ./ (1 .+ exp.(0.6 .- 0.7 .* data.risk .- 1.1 .* positive))
            @test data[!, probabilities[j]] ≈ p
        end
    end
    noisy = ppi_surveillance(600; noise=3.0)
    @test oracle == noisy.oracle
    @test mask.observed == noisy.mask.observed
    @test data.pred3 != noisy.data.pred3
    mnar = ppi_surveillance(600; mnar=true)
    @test mnar.oracle == oracle
    @test mnar.mask.observed != mask.observed
    @test mnar.data.p2 == data.p2
    @test_throws ArgumentError ppi_surveillance(0)
    @test_throws ArgumentError ppi_surveillance(3; noise=-1)
end

@testset "Reference measurement and prediction augmentation" begin
    survey = ppi_surveillance()
    (; data, mask, outcomes, oracle, probabilities) = survey
    original = copy(data)
    # For singleton means the WOV root is the ratio of two weighted totals.
    expected = map(eachindex(outcomes)) do j
        w = mask.observed[:, j] ./ data[!, probabilities[j]]
        sum(w .* oracle[:, j]) / sum(w)
    end
    for method in (:va_ppi_f, :va_ppi_m)
        fit = ppi_prevalence(survey; method)
        @test fit.wov ≈ expected
        @test size(fit.ic) == size(oracle)
        @test fit.estimate ≈ fit.wov - fit.augmentation * fit.contrasts
        @test all(isfinite, fit.se)
        fitted = ppi_prevalence(survey; fitted=true, method)
        @test all(isfinite, fitted.estimate)
        @test all(isfinite, fitted.se)
    end
    @test isequal(data, original)
end
end
