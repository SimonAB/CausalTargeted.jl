# SPDX-License-Identifier: MIT

@testset "Spatial confounding (Spatial+, Conley HAC, Moran's I, block CV)" begin
    @testset "spatial_basis and transform_spatial_basis" begin
        rng = StableRNG(101)
        S = rand(rng, 60, 2)
        B_tps, spec_tps = spatial_basis(S; n_knots = 12, kernel = :tps)
        @test size(B_tps) == (60, 1 + 2 + 12)
        @test all(isfinite, B_tps)
        @test all(==(1.0), B_tps[:, 1])
        B_eval = transform_spatial_basis(spec_tps, S[1:10, :])
        @test B_eval ≈ B_tps[1:10, :] atol = 1e-12

        B_rbf, spec_rbf = spatial_basis(S; n_knots = 10, kernel = :rbf)
        @test size(B_rbf) == (60, 1 + 2 + 10)
        @test all(isfinite, B_rbf)
        @test transform_spatial_basis(spec_rbf, S[1:5, :]) ≈ B_rbf[1:5, :] atol = 1e-12

        # 1D coordinates
        S1 = rand(rng, 30, 1)
        B1, spec1 = spatial_basis(S1; n_knots = 6, kernel = :tps)
        @test size(B1) == (30, 1 + 1 + 6)
        @test all(isfinite, B1)

        @test_throws ArgumentError spatial_basis(S; kernel = :unknown)
    end

    @testset "spatial_block_folds partitions into K contiguous non-empty blocks" begin
        rng = StableRNG(102)
        S = rand(rng, 100, 2)
        folds = spatial_block_folds(S, 5)
        @test length(folds) == 5
        @test all(!isempty, folds)
        @test sort(reduce(vcat, folds)) == collect(1:100)
        @test_throws ArgumentError spatial_block_folds(S, 1)
        @test_throws ArgumentError spatial_block_folds(S, 101)
    end

    @testset "morans_i detects spatial autocorrelation vs white noise" begin
        rng = StableRNG(103)
        S = rand(rng, 120, 2)
        smooth_field = [sin(π * S[i, 1]) + cos(π * S[i, 2]) for i in 1:120]
        noise = randn(rng, 120)
        m_smooth = morans_i(smooth_field, S)
        m_noise = morans_i(noise, S)
        @test m_smooth.I > 0.5
        @test m_smooth.p_value < 1e-6
        @test abs(m_noise.I) < 0.25
    end

    @testset "spatial_hac_variance inflates SE under spatial correlation" begin
        rng = StableRNG(104)
        S = rand(rng, 150, 2)
        # Spatially correlated influence function
        ic_corr = [sin(2π * S[i, 1]) * cos(2π * S[i, 2]) + 0.1 * randn(rng) for i in 1:150]
        hac_bart = spatial_hac_variance(ic_corr, S; bandwidth = 0.25, kernel = :bartlett)
        hac_gaus = spatial_hac_variance(ic_corr, S; bandwidth = 0.15, kernel = :gaussian)
        @test hac_bart.se > hac_bart.se_iid
        @test hac_gaus.se > hac_gaus.se_iid
        @test hac_bart.effective_neighbours > 1.0
        @test_throws ArgumentError spatial_hac_variance(ic_corr, S; kernel = :bogus)
    end

    @testset "run_spatial_plus removes smooth spatial confounding bias" begin
        df, truth = simulate_spatial_confounding(250; β = 1.5, σ_a = 0.6, σ_y = 0.5, rng = StableRNG(2026))
        # Naive OLS ignoring space is heavily biased upward (~2.6 vs 1.5)
        X_naive = hcat(ones(nrow(df)), df.A, df.W)
        β_naive = (X_naive \ df.Y)[2]
        @test abs(β_naive - truth.β) > 0.5

        res = run_spatial_plus(
            df, :A, :Y, [:s1, :s2];
            baseline = [:W],
            folds = 5,
            rng = StableRNG(2026),
        )
        @test res isa SpatialPlusResult
        @test abs(res.estimate - truth.β) < 0.25
        @test res.ci_low < truth.β < res.ci_high
        @test res.se >= res.se_iid
        @test res.diagnostics.spatial_overlap_status === :good
        @test res.diagnostics.morans_i_exposure > res.diagnostics.morans_i_exposure_resid
        @test length(res.ic) == nrow(df)
        @test occursin("SpatialPlusResult", sprint(show, res))

        # RBF kernel & spatial_block strategy also run cleanly
        res_rbf = run_spatial_plus(
            df, :A, :Y, [:s1, :s2];
            baseline = [:W],
            kernel = :rbf,
            rng = StableRNG(2026),
        )
        @test abs(res_rbf.estimate - truth.β) < 0.30
        res_block = run_spatial_plus(
            df, :A, :Y, [:s1, :s2];
            baseline = [:W],
            fold_strategy = :spatial_block,
            rng = StableRNG(2026),
        )
        @test isfinite(res_block.estimate) && res_block.fold_strategy === :spatial_block
    end

    @testset "spatial_confounding_diagnostics flags collinear exposure" begin
        rng = StableRNG(303)
        n = 120
        s1 = rand(rng, n)
        s2 = rand(rng, n)
        # Exposure is almost purely a smooth function of space (tiny noise)
        a_collinear = [sin(π * s1[i]) + 0.5 * s2[i] + 1e-4 * randn(rng) for i in 1:n]
        y = 1.0 .* a_collinear .+ randn(rng, n)
        df_col = DataFrame(s1 = s1, s2 = s2, A = a_collinear, Y = y)
        diag = spatial_confounding_diagnostics(df_col, :A, :Y, [:s1, :s2])
        @test diag.r2_exposure_space > 0.98
        @test diag.spatial_overlap_status === :collinear
    end

    @testset "Monte Carlo coverage & bias reduction" begin
        n_rep = 20
        β_true = 1.2
        estimates = Float64[]
        covered = 0
        for r in 1:n_rep
            df, _ = simulate_spatial_confounding(180; β = β_true, rng = StableRNG(500 + r))
            res = run_spatial_plus(df, :A, :Y, [:s1, :s2]; baseline = [:W], folds = 4)
            push!(estimates, res.estimate)
            if res.ci_low <= β_true <= res.ci_high
                covered += 1
            end
        end
        @test abs(mean(estimates) - β_true) < 0.12
        @test covered / n_rep >= 0.75
    end

    @testset "metric = :haversine supports WGS84 (lon, lat) in km" begin
        # Glasgow (-4.2518, 55.8642) to Edinburgh (-3.1883, 55.9533) ≈ 67 km
        cities = [-4.2518 55.8642; -3.1883 55.9533]
        D_km = CausalTargeted._pairwise_haversine(cities, cities)
        @test 65.0 < D_km[1, 2] < 69.0
        @test D_km[1, 1] ≈ 0.0

        # Synthetic Scottish field grid in WGS84 (lon, lat)
        rng = StableRNG(777)
        n = 200
        lon = -5.0 .+ 2.0 .* rand(rng, n)
        lat = 55.5 .+ 1.0 .* rand(rng, n)
        U = [sin(2.0 * (lon[i] + 5.0)) * cos(3.0 * (lat[i] - 55.5)) for i in 1:n]
        A = 1.5 .* U .+ 0.6 .* randn(rng, n)
        Y = 1.4 .* A .+ 2.0 .* U .+ 0.5 .* randn(rng, n)
        df_gis = DataFrame(lon = lon, lat = lat, A = A, Y = Y)

        res = run_spatial_plus(
            df_gis, :A, :Y, [:lon, :lat];
            metric = :haversine,
            hac_bandwidth = 25.0,  # 25 km Conley cutoff
            rng = StableRNG(777),
        )
        @test abs(res.estimate - 1.4) < 0.25
        @test res.ci_low < 1.4 < res.ci_high
        @test res.hac_bandwidth == 25.0
        @test_throws ArgumentError spatial_basis(rand(rng, 20, 3); metric = :haversine)
        @test_throws ArgumentError CausalTargeted._pairwise_haversine([0.0 95.0], [0.0 0.0])
    end
end
