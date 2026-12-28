using Test
using CausalTargeted
using DataFrames
using Distributions
using StableRNGs
using Statistics

@testset "Issue #55: Joint bivariate hierarchical cluster model" begin
    @testset "Gaussian + Gaussian recovers positive cluster and negative residual correlations" begin
        rng = StableRNG(5501)
        K = 40
        n_per = 10
        ρb_true = 0.75
        ρe_true = -0.50
        rows = NamedTuple[]
        for cl in 1:K
            z1, z2 = randn(rng), randn(rng)
            b1 = 0.8 * z1
            b2 = 0.7 * (ρb_true * z1 + sqrt(1.0 - ρb_true^2) * z2)
            for _ in 1:n_per
                w = randn(rng)
                e1_z, e2_z = randn(rng), randn(rng)
                e1 = 0.5 * e1_z
                e2 = 0.5 * (ρe_true * e1_z + sqrt(1.0 - ρe_true^2) * e2_z)
                y1 = 1.0 + 0.4 * w + b1 + e1
                y2 = -0.5 + 0.3 * w + b2 + e2
                push!(rows, (cluster = cl, W = w, Y1 = y1, Y2 = y2))
            end
        end
        df = DataFrame(rows)
        fit = fit_bayesian_bivariate_cluster(df, :Y1, :Y2, [:W]; cluster = :cluster, family2 = :gaussian, n_draws = 800, rng = StableRNG(5502))
        @test fit isa BayesianBivariateClusterFit
        @test fit.status === :converged
        @test fit.metadata.intervals_available && isfinite(fit.metadata.hessian_condition)
        failed = fit_bayesian_bivariate_cluster(df, :Y1, :Y2, [:W]; cluster=:cluster, maxiter=1)
        @test !failed.metadata.intervals_available
        @test all(isnan, failed.posterior_covariance)
        @test isnan(failed.rho_cluster.lower) && isnan(failed.rho_resid.prob_gt)
        @test fit.rho_cluster.mean > 0.4
        @test fit.rho_cluster.prob_gt > 0.95
        @test fit.rho_resid.mean < -0.25
        @test fit.rho_resid.prob_lt > 0.95
    end

    @testset "Gaussian + Poisson recovers coupled cluster heterogeneity" begin
        rng = StableRNG(5503)
        K = 48
        n_per = 10
        ρb_true = -0.75
        rows = NamedTuple[]
        b1s = Float64[]
        b2s = Float64[]
        for cl in 1:K
            z1, z2 = randn(rng), randn(rng)
            b1 = 0.7 * z1
            b2 = 0.65 * (ρb_true * z1 + sqrt(1.0 - ρb_true^2) * z2)
            push!(b1s, b1); push!(b2s, b2)
            for _ in 1:n_per
                w = randn(rng)
                y1 = 1.0 + 0.3 * w + b1 + 0.5 * randn(rng)
                λ2 = exp(0.8 + 0.2 * w + b2)
                y2 = rand(rng, Distributions.Poisson(λ2))
                push!(rows, (cluster = cl, W = w, Y1 = y1, Y2 = y2))
            end
        end
        df_gp = DataFrame(rows)
        realised_cor = cor(b1s, b2s)
        fit_gp = fit_bayesian_bivariate_cluster(df_gp, :Y1, :Y2, [:W]; cluster = :cluster, family2 = :poisson, n_draws = 600, rng = StableRNG(5504))
        @test fit_gp isa BayesianBivariateClusterFit
        @test fit_gp.status === :converged
        @test fit_gp.rho_resid === nothing
        @test fit_gp.rho_cluster.mean < -0.25
        @test fit_gp.rho_cluster.lower <= realised_cor <= fit_gp.rho_cluster.upper
        @test fit_gp.rho_cluster.prob_lt > 0.95
    end
end
