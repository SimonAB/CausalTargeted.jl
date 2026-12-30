module PPITransitionTests

using CausalTargeted
using DataFrames
using Distributions: Normal, cquantile
using LinearAlgebra
using StableRNGs
using Statistics
using Test

const CT = CausalTargeted

_logistic(x) = inv(1 + exp(-x))

function simulate_surveillance_panel(n::Integer; seed::Integer = 901, noise::Real = 0.5)
    rng = StableRNG(seed)
    T = 5
    risk = Float64.(rand(rng, n) .< 0.5)
    Y_full = zeros(Float64, n, T)
    for i in 1:n
        Y_full[i, 1] = Float64(rand(rng) < 0.10 + 0.20 * risk[i])
        for t in 2:T
            p_inf = 0.12 + 0.18 * risk[i] + 0.52 * Y_full[i, t - 1]
            Y_full[i, t] = Float64(rand(rng) < p_inf)
        end
    end
    df = DataFrame(risk = risk)
    P = ones(Float64, n, T)
    R = trues(n, T)
    histories = [Symbol[]]
    outcomes = [Symbol(:y, t) for t in 1:T]
    predictions = [Symbol(:pred, t) for t in 1:T]
    probabilities = [Symbol(:p, t) for t in 1:T]
    for t in 1:T
        eps = randn(rng, n)
        df[!, predictions[t]] = _logistic.(3.0 .* (Y_full[:, t] .+ noise .* eps .- 0.35))
        if t > 1
            lag = Symbol(:seen_pos, t - 1)
            df[!, lag] = Float64.(isequal.(df[!, outcomes[t - 1]], 1.0))
            push!(histories, [:risk, lag])
            η = -0.4 .+ 0.6 .* risk .+ 0.9 .* df[!, lag]
            P[:, t] = _logistic.(η)
            R[:, t] = rand(rng, n) .< P[:, t]
        end
        df[!, probabilities[t]] = P[:, t]
        df[!, outcomes[t]] = ifelse.(R[:, t], Y_full[:, t], missing)
    end
    return (; data = df, outcomes, predictions, probabilities, histories,
            times = collect(0.0:4.0), Y_full, P, R)
end

function analytical_truth(s::Int, t::Int)
    1 <= s < t <= 5 || error("expected 1 <= s < t <= 5")
    joint = 0.0
    p_s0 = 0.0
    for z in (0.0, 1.0)
        q1 = 0.10 + 0.20 * z
        dist = [1.0 - q1, q1]
        a0 = 0.12 + 0.18 * z
        a1 = a0 + 0.52
        M = [1.0 - a0 a0;
             1.0 - a1 a1]
        for _ in 2:s
            dist = vec(dist' * M)
        end
        Ms = M^(t - s)
        p_s0 += 0.5 * dist[1]
        joint += 0.5 * dist[1] * Ms[1, 2]
    end
    return (; joint, conditional = joint / p_s0, p_s0)
end

function oracle_pair_wov(y_s, y_t, w)
    denom = sum(w)
    θ = sum(w .* (1.0 .- y_s) .* y_t) / denom
    ic = (w .* ((1.0 .- y_s) .* y_t .- θ)) ./ mean(w)
    return θ, ic
end

@testset "VisitPairTransition and ConditionalAcquisition validation and edge cases" begin
    @test_throws ArgumentError VisitPairTransition(2, 2)
    @test_throws ArgumentError VisitPairTransition(4, 2)
    @test_throws ArgumentError VisitPairTransition(0, 2)
    @test_throws ArgumentError VisitPairTransition(Tuple{Int,Int}[])
    @test_throws ArgumentError VisitPairTransition([(1, 2), (3, 2)])
    @test_throws ArgumentError VisitPairTransition([(1, 2), (1, 2)])
    @test_throws ArgumentError ConditionalAcquisition(2, 2)
    @test_throws ArgumentError ConditionalAcquisition(4, 2)
    @test_throws ArgumentError ConditionalAcquisition(0, 2)

    panel = simulate_surveillance_panel(120; seed = 11)
    @test_throws ArgumentError LongitudinalPPISpec(;
        panel.outcomes, panel.predictions, panel.times,
        observation = KnownObservation(panel.probabilities),
        target = VisitPairTransition(2, 6),
    )
    @test_throws ArgumentError LongitudinalPPISpec(;
        panel.outcomes, panel.predictions, panel.times,
        observation = KnownObservation(panel.probabilities),
        target = ConditionalAcquisition(2, 6),
    )
    @test_throws ArgumentError LongitudinalPPISpec(;
        panel.outcomes, panel.predictions, panel.times,
        observation = KnownObservation(panel.probabilities),
        target = VisitPairTransition(1, 3),
        visit_sets = :singleton,
    )
    @test_throws ArgumentError LongitudinalPPISpec(;
        panel.outcomes, panel.predictions, panel.times,
        observation = KnownObservation(panel.probabilities),
        target = ConditionalAcquisition(1, 3),
        visit_sets = [[1, 2], [1, 3]],
    )

    # Empty pair support: no subject observed at both visit 2 and visit 3.
    empty_df = copy(panel.data)
    for i in 1:nrow(empty_df)
        if !ismissing(empty_df.y2[i])
            empty_df.y3[i] = missing
        end
    end
    for tgt in (VisitPairTransition(2, 3), ConditionalAcquisition(2, 3))
        spec = LongitudinalPPISpec(;
            panel.outcomes, panel.predictions, panel.times,
            structurally_observed = [1],
            observation = KnownObservation(panel.probabilities),
            target = tgt, provenance = :synthetic,
        )
        @test_throws ArgumentError run_longitudinal_ppi(empty_df, spec; method = :wov)
        @test_throws ArgumentError run_longitudinal_ppi(empty_df, spec; method = :va_ppi_f)
    end

    # Zero denominator: Y_s = 1 for every observed subject at visit s.
    zero_den_df = copy(panel.data)
    zero_den_df.y1 .= 1.0
    acq_spec = LongitudinalPPISpec(;
        panel.outcomes, panel.predictions, panel.times,
        structurally_observed = [1],
        observation = KnownObservation(panel.probabilities),
        target = ConditionalAcquisition(1, 3), provenance = :synthetic,
    )
    @test_throws ArgumentError run_longitudinal_ppi(zero_den_df, acq_spec; method = :wov)
    @test_throws ArgumentError run_longitudinal_ppi(zero_den_df, acq_spec; method = :va_ppi_f)

    # Guard direct _ppi_finish with zero/negative denominator.
    base_bad = (estimate = [0.2, 0.0], ic = zeros(10, 2))
    @test_throws ArgumentError CT._ppi_finish(
        (target = ConditionalAcquisition(1, 3),), :wov, base_bad, CT._PPIRef[], (;);
        level = 0.95, correction = :none,
    )
end

@testset "Exact WOV, delta-method IF, and Gateaux derivative checks" begin
    panel = simulate_surveillance_panel(200; seed = 42, noise = 0.4)
    df = panel.data

    # 1. Exact WOV and IF oracle for VisitPairTransition (single and multi-pair).
    pairs = [(1, 3), (2, 5)]
    jt_spec = LongitudinalPPISpec(;
        panel.outcomes, panel.predictions, panel.times,
        structurally_observed = [1],
        observation = KnownObservation(panel.probabilities),
        target = VisitPairTransition(pairs), provenance = :synthetic,
    )
    jt_wov = run_longitudinal_ppi(df, jt_spec; method = :wov)
    for (k, (s, t)) in enumerate(pairs)
        w = (panel.R[:, s] ./ panel.P[:, s]) .* (panel.R[:, t] ./ panel.P[:, t])
        y_s = coalesce.(df[!, panel.outcomes[s]], 0.0)
        y_t = coalesce.(df[!, panel.outcomes[t]], 0.0)
        θ_ref, ic_ref = oracle_pair_wov(y_s, y_t, w)
        @test jt_wov.estimate[k] ≈ θ_ref atol = 1e-12
        @test jt_wov.wov[k] ≈ θ_ref atol = 1e-12
        @test jt_wov.ic[:, k] ≈ ic_ref atol = 1e-12
        @test jt_wov.diagnostics.support[k].effective_n ≈ sum(w)^2 / sum(abs2, w)
    end
    @test jt_wov.covariance ≈ (jt_wov.ic' * jt_wov.ic) / nrow(df)^2 atol = 1e-12

    # 2. Exact WOV and delta-method IF oracle for ConditionalAcquisition.
    acq_spec = LongitudinalPPISpec(;
        panel.outcomes, panel.predictions, panel.times,
        structurally_observed = [1],
        observation = KnownObservation(panel.probabilities),
        target = ConditionalAcquisition(2, 4), provenance = :synthetic,
    )
    acq_wov = run_longitudinal_ppi(df, acq_spec; method = :wov)
    w_num = (panel.R[:, 2] ./ panel.P[:, 2]) .* (panel.R[:, 4] ./ panel.P[:, 4])
    w_den = panel.R[:, 2] ./ panel.P[:, 2]
    y2 = coalesce.(df[!, panel.outcomes[2]], 0.0)
    y4 = coalesce.(df[!, panel.outcomes[4]], 0.0)
    θ_num, ic_num = oracle_pair_wov(y2, y4, w_num)
    θ_den, ic_den = oracle_pair_wov(y2, ones(nrow(df)), w_den)
    ψ_ref = θ_num / θ_den
    ic_psi_ref = (ic_num .- ψ_ref .* ic_den) ./ θ_den
    @test only(acq_wov.estimate) ≈ ψ_ref atol = 1e-12
    @test only(acq_wov.wov) ≈ ψ_ref atol = 1e-12
    @test vec(acq_wov.ic) ≈ ic_psi_ref atol = 1e-12
    @test only(acq_wov.se) ≈ sqrt(sum(abs2, ic_psi_ref)) / nrow(df) atol = 1e-12
    @test acq_wov.diagnostics.support[1].contributing == count(panel.R[:, 2] .& panel.R[:, 4])
    @test acq_wov.diagnostics.support[2].contributing == count(panel.R[:, 2])

    # 3. Finite-difference Gateaux derivative with LogisticObservation (refits nuisance).
    for tgt in (VisitPairTransition(2, 4), ConditionalAcquisition(2, 4))
        spec = LongitudinalPPISpec(;
            panel.outcomes, panel.predictions, panel.times,
            structurally_observed = [1],
            observation = LogisticObservation(panel.histories),
            target = tgt, provenance = :synthetic,
        )
        for method in (:va_ppi_f, :va_ppi_m)
            fit = run_longitudinal_ppi(df, spec; method)
            @test abs(sum(fit.ic)) < 1e-9
            @test fit.diagnostics.support[1].effective_n > 0
            # Reconstruct linear augmentation matrix W_θ before ratio transformation
            roots0 = CT._ppi_roots(df, spec, method, :none)
            k = length(fit.contrasts)
            D = reduce(hcat, [r.observed.ic .- r.reference.ic for r in roots0.refs])
            W_theta, _, _ = CT._ppi_projection(roots0.base.ic, D)
            for i in (1, 25, 101, nrow(df))
                δ = 1e-4
                function eval_perturbed(ε)
                    cw = ones(nrow(df))
                    cw[i] += ε
                    rt = CT._ppi_roots(df, spec, method, :none; case_weights = cw)
                    Δ = reduce(vcat, [r.observed.estimate .- r.reference.estimate for r in rt.refs])
                    θ_p = rt.base.estimate - W_theta * Δ
                    return tgt isa ConditionalAcquisition ? [θ_p[1] / θ_p[2]] : θ_p
                end
                fd = nrow(df) .* (eval_perturbed(δ) .- eval_perturbed(-δ)) ./ (2δ)
                @test fd ≈ fit.ic[i, :] atol = 1e-5 rtol = 1e-5
            end
        end
    end

    # 4. :df and :md corrections work cleanly.
    for tgt in (VisitPairTransition([(1, 3), (2, 5)]), ConditionalAcquisition(2, 4))
        spec = LongitudinalPPISpec(;
            panel.outcomes, panel.predictions, panel.times,
            structurally_observed = [1],
            observation = KnownObservation(panel.probabilities),
            target = tgt, provenance = :synthetic,
        )
        base_none = run_longitudinal_ppi(df, spec; method = :va_ppi_f, correction = :none)
        fit_df = run_longitudinal_ppi(df, spec; method = :va_ppi_f, correction = :df)
        fit_md = run_longitudinal_ppi(df, spec; method = :va_ppi_f, correction = :md)
        d_eq = tgt isa ConditionalAcquisition ? 2 : 2
        @test fit_df.covariance ≈ (nrow(df) / (nrow(df) - d_eq)) .* base_none.covariance
        @test all(isfinite, fit_md.se) && all(>(0), fit_md.se)
    end
end

@testset "Known-answer recovery on 5-visit binary surveillance data" begin
    panel = simulate_surveillance_panel(5000; seed = 2026, noise = 0.3)
    df = panel.data

    # Single and multi-pair VisitPairTransition
    pairs = [(1, 3), (2, 4), (1, 5)]
    jt_spec = LongitudinalPPISpec(;
        panel.outcomes, panel.predictions, panel.times,
        structurally_observed = [1],
        observation = LogisticObservation(panel.histories),
        target = VisitPairTransition(pairs), provenance = :synthetic,
    )
    truths_jt = [analytical_truth(s, t).joint for (s, t) in pairs]
    jt_wov = run_longitudinal_ppi(df, jt_spec; method = :wov)
    for method in (:wov, :va_ppi_f, :va_ppi_m)
        fit = run_longitudinal_ppi(df, jt_spec; method)
        @test length(fit.estimate) == length(pairs)
        @test size(fit.covariance) == (length(pairs), length(pairs))
        for k in eachindex(pairs)
            @test abs(fit.estimate[k] - truths_jt[k]) < 3.5 * fit.se[k]
            @test fit.ci_lower[k] < fit.estimate[k] < fit.ci_upper[k]
        end
        if method !== :wov
            @test all(fit.se .<= jt_wov.se .+ 1e-4)
        end
    end

    # ConditionalAcquisition
    for (s, t) in ((1, 4), (2, 5))
        truth_cond = analytical_truth(s, t).conditional
        acq_spec = LongitudinalPPISpec(;
            panel.outcomes, panel.predictions, panel.times,
            structurally_observed = [1],
            observation = LogisticObservation(panel.histories),
            target = ConditionalAcquisition(s, t), provenance = :synthetic,
        )
        acq_wov = run_longitudinal_ppi(df, acq_spec; method = :wov)
        for method in (:wov, :va_ppi_f, :va_ppi_m)
            fit = run_longitudinal_ppi(df, acq_spec; method)
            @test length(fit.estimate) == 1
            @test abs(only(fit.estimate) - truth_cond) < 3.5 * only(fit.se)
            if method !== :wov
                @test only(fit.se) <= only(acq_wov.se) + 1e-4
            end
        end
    end
end

@testset "Constant-prediction equivalence to WOV" begin
    panel = simulate_surveillance_panel(300; seed = 77)
    df_const = copy(panel.data)
    df_const.pred2 .= 0.35
    df_const.pred4 .= 0.65

    # When both visits in the pair are masked (masks = :minimal), constant predictions
    # induce zero contrast variation and VA-PPI-F / VA-PPI-M equal WOV identically.
    for tgt in (VisitPairTransition(2, 4), ConditionalAcquisition(2, 4))
        spec = LongitudinalPPISpec(;
            panel.outcomes, panel.predictions, panel.times,
            structurally_observed = [1],
            observation = KnownObservation(panel.probabilities),
            target = tgt, masks = :minimal, provenance = :synthetic,
        )
        base = run_longitudinal_ppi(df_const, spec; method = :wov)
        for method in (:va_ppi_f, :va_ppi_m)
            fit = run_longitudinal_ppi(df_const, spec; method)
            @test fit.diagnostics.rank == 0
            @test fit.estimate == base.estimate
            @test fit.se == base.se
            @test fit.covariance == base.covariance
        end
    end

    # Even with masks = :all and structural baseline, identically zero predictions
    # at the target visit yield zero proxy (1 - y_1) * 0 = 0 and reduce to WOV identically.
    df_zero = copy(panel.data)
    for col in panel.predictions
        df_zero[!, col] .= 0.0
    end
    for tgt in (VisitPairTransition(1, 3), ConditionalAcquisition(1, 3))
        spec = LongitudinalPPISpec(;
            panel.outcomes, panel.predictions, panel.times,
            structurally_observed = [1],
            observation = KnownObservation(panel.probabilities),
            target = tgt, masks = :all, provenance = :synthetic,
        )
        base = run_longitudinal_ppi(df_zero, spec; method = :wov)
        for method in (:va_ppi_f, :va_ppi_m)
            fit = run_longitudinal_ppi(df_zero, spec; method)
            @test fit.diagnostics.rank == 0
            @test fit.estimate == base.estimate
            @test fit.se == base.se
        end
    end
end

if get(ENV, "UNIT_STRESS", "0") == "1"
@testset "Monte Carlo coverage check (40 reps, n = 400)" begin
    reps = 40
    n = 400
    truth = analytical_truth(2, 4)

    for (tgt, truth_val, use_logistic) in (
        (VisitPairTransition(2, 4), truth.joint, false),
        (ConditionalAcquisition(2, 4), truth.conditional, true),
    )
        for method in (:wov, :va_ppi_f, :va_ppi_m)
            covered = 0
            for r in 1:reps
                panel = simulate_surveillance_panel(n; seed = 50_000 + r, noise = 0.4)
                obs = use_logistic ? LogisticObservation(panel.histories) :
                                     KnownObservation(panel.probabilities)
                spec = LongitudinalPPISpec(;
                    panel.outcomes, panel.predictions, panel.times,
                    structurally_observed = [1],
                    observation = obs, target = tgt, provenance = :synthetic,
                )
                fit = run_longitudinal_ppi(panel.data, spec; method, level = 0.95)
                @test isfinite(only(fit.se)) && only(fit.se) > 0
                covered += (only(fit.ci_lower) <= truth_val <= only(fit.ci_upper))
            end
            coverage = covered / reps
            @test 0.85 <= coverage <= 1.0
        end
    end
end
else
    @info "Skipping longitudinal PPI Monte Carlo coverage check (set UNIT_STRESS=1)"
end

end
