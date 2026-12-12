module PPIInferenceTests
using Test, CausalTargeted, LinearAlgebra
const CT = CausalTargeted

@testset "VA-PPI subject projection and reported contrasts" begin
    # Orthogonal subject directions give an exact least-squares projection.
    x = [1., -1., 1., -1.]
    y = [1., 1., -1., -1.]
    ic = [2x+y x-y]
    W, r, _ = @inferred CT._ppi_projection(ic, [x 2x])
    @test r == 1
    @test W * [1., 2.] ≈ [2., 1.]
    @test [x 2x] * W' ≈ [2x x]
    @test CT._ppi_projection(ic, zeros(4, 2))[2] == 0
    @test CT._ppi_projection(ic, zeros(4, 0))[2] == 0
    @test_throws ArgumentError CT._ppi_projection(ic, Matrix{Float64}(I,4,4))

    base = (estimate = [1., 4.], ic = ic)
    pair = (observed = (estimate = [1., 2.], ic = [x 2x]),
            reference = (estimate = zeros(2), ic = zeros(4, 2)), mask = [falses(1)])
    finish(t, correction) = CT._ppi_finish((target = t,), :va_ppi_f,
        base, [pair], (;); level = 0.95, correction)
    result = finish(VisitMeans(), :none)
    @test result.estimate ≈ [-1., 3.]
    @test result.ic ≈ [y -y]
    @test result.covariance ≈ [1. -1.; -1. 1.] / 4
    @test result.ci_upper - result.estimate ≈ fill(0.97998199227, 2)
    @test finish(VisitMeans(), :df).covariance ≈ 2result.covariance
    change = finish(VisitMeanChange(1, 2), :none)
    @test change.wov == [3.]
    @test change.estimate ≈ [4.]
    @test change.se ≈ [1.]
    @test change.estimate ≈ change.wov - change.augmentation * change.contrasts
    @test change.diagnostics.rank == 1
    @test_throws ArgumentError finish(VisitMeans(), :unknown)
end
end
