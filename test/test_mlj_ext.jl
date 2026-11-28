    @testset "MLJFlux optional learners" begin
        # Extensions load when their weakdeps are present in the environment.
        using MLJ
        using MLJLinearModels
        using MLJFlux
        ext = Base.get_extension(CausalTargeted, :CausalTargetedMLJFluxExt)
        @test ext !== nothing
        @test Base.get_extension(CausalTargeted, :CausalTargetedMLJExt) !== nothing
        X = randn(StableRNG(7), 60, 3)
        y = Float64.(sin.(X[:, 1]) .+ 0.1 .* randn(StableRNG(8), 60))
        sl = fit_super_learner(
            X, y;
            learners = (:mlj_mlp, :mean),
            family = :gaussian,
            folds = 2,
            metalearner = :invmse,
            rng = StableRNG(9),
        )
        @test sl isa SuperLearnerFit
        pred = predict_super_learner(sl, X)
        @test length(pred) == 60
        @test all(isfinite, pred)

        s = Float64.(randn(StableRNG(10), 60) .> 0.0)
        slb = fit_super_learner(
            X, s;
            learners = (:mlj_nn_binary, :mean),
            family = :binomial,
            folds = 2,
            metalearner = :invmse,
            rng = StableRNG(11),
        )
        predb = predict_super_learner(slb, X)
        @test length(predb) == 60
        @test all(isfinite, predb)
    end

    @testset "Unloaded MLJ and MLJFlux learners throw loudly" begin
        code = """
        using CausalTargeted, StableRNGs
        @assert Base.get_extension(CausalTargeted, :CausalTargetedMLJExt) === nothing
        @assert Base.get_extension(CausalTargeted, :CausalTargetedMLJFluxExt) === nothing
        rng = StableRNG(71)
        X = hcat(ones(30), randn(rng, 30, 2))
        y = 0.5 .+ X[:, 2] .+ 0.1 .* randn(rng, 30)
        yb = Float64.(X[:, 2] .> 0.0)
        for lrn in (:mlj_ridge, :mlj_lasso, :mlj_elasticnet, :glmnet, :glmnet_lasso, :glmnet_ridge, :mlj_mlp)
            caught = try
                fit_super_learner(X, y; learners = (lrn,), family = :gaussian, folds = 2, rng = StableRNG(1))
                nothing
            catch err
                err
            end
            @assert caught isa ErrorException "Expected ErrorException for \$lrn, got \$(typeof(caught))"
            msg = sprint(showerror, caught)
            @assert occursin("is not loaded", msg) || occursin("is not available", msg) "Unexpected message for \$lrn: \$msg"
        end
        for lrn in (:mlj_logistic, :mlj_nn_binary)
            caught = try
                fit_super_learner(X, yb; learners = (lrn,), family = :binomial, folds = 2, rng = StableRNG(1))
                nothing
            catch err
                err
            end
            @assert caught isa ErrorException "Expected ErrorException for \$lrn, got \$(typeof(caught))"
            msg = sprint(showerror, caught)
            @assert occursin("is not loaded", msg) || occursin("is not available", msg) "Unexpected message for \$lrn: \$msg"
        end
        """
        command = `$(Base.julia_cmd()) --project=$(dirname(Base.active_project())) --threads=auto -e $code`
        @test success(pipeline(command; stdout = devnull))
    end
