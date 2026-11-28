using Aqua
using CausalTargeted

@testset "Aqua.jl" begin
    Aqua.test_all(
        CausalTargeted;
        ambiguities = false,
        deps_compat = (
            check_extras = false,
        ),
    )
end
