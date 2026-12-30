using CausalTargeted
using DataFrames
using StableRNGs
using Test

"""
    single_treated_panel(; periods, rng) -> DataFrame

Balanced panel with one treated unit (`unit == 1`) adopting at the last period.
"""
function single_treated_panel(; periods = 2, rng = StableRNG(1))
    rows = NamedTuple[]
    for unit in 1:12, time in 1:periods
        adopter = unit == 1
        treat = adopter && (periods == 2 || time == periods) ? 1.0 : 0.0
        push!(rows, (; unit, time, treat, cohort = adopter ? "late" : "never",
                     X = unit / 12, Y = randn(rng) + time))
    end
    return DataFrame(rows)
end

@testset "DiD withholds uncertainty for a single-unit arm" begin
    panel = single_treated_panel()

    @testset "2x2 with covariates = $covariates" for covariates in (Symbol[], [:X])
        result = run_did_2x2(panel; covariates)
        @test isfinite(result.att)
        @test all(isnan, (result.se, result.ci_lower, result.ci_upper))
    end

    @testset "staggered with covariates = $covariates" for covariates in (Symbol[], [:X])
        cells = run_did_staggered(single_treated_panel(periods = 3); covariates)
        @test all(isfinite, cells.att)
        @test all(isnan, cells.se)
        aggregate = aggregate_did(cells)
        @test isfinite(aggregate.att)
        @test isnan(aggregate.se)
        @test aggregate.covariance_status === :unavailable
    end
end
