# From the CausalTargeted checkout:
# julia --project=. --threads=auto examples/ppi_surveillance.jl
using CausalDynamics: DiscreteTimeCDM, ObservationBridge, simulate_observed_panel,
                     observation_mask, apply_observation_mask
using CausalTargeted
using DataFrames, StableRNGs, Statistics

"""
    ppi_surveillance(n=1200; seed=813, noise=0.7, offset=0.0, mnar=false)

Simulate five scheduled visits to independent animals. Return separate analysis
data, observation mask, complete sample outcomes (for validation only) and
population prevalence. Change proxy noise or the reference sampling rate while
keeping the underlying animals and random innovations paired across designs.

The synthetic reference test measures infection without error. With `mnar=true`
unrecorded current infection affects recording. The supplied working probabilities
then omit this dependence on purpose, illustrating a failure of sequential MAR.
"""
function ppi_surveillance(n::Integer=1200; seed=813, noise=0.7, offset=0.0, mnar=false)
    n > 0 || throw(ArgumentError("n must be positive"))
    isfinite(noise) && noise >= 0 || throw(ArgumentError("noise must be finite and non-negative"))
    isfinite(offset) || throw(ArgumentError("offset must be finite"))
    rng = StableRNG(seed)
    times = 0:4
    logistic(x) = inv(1 + exp(-x))
    # Column j = 1 is model time 0. Risk persists for each animal.
    cdm = DiscreteTimeCDM(
        [:risk, :infection, :error];
        initialise = rng -> begin
            risk = Float64(rand(rng) < 0.5)
            infection = Float64(rand(rng) < 0.10 + 0.20risk)
            (; risk, infection, error=randn(rng))
        end,
        sample_noise = (rng, state, j) -> (u=rand(rng), error=randn(rng)),
        step = (state, j, innovation, intervention) -> begin
            p = 0.12 + 0.18state.risk + 0.52state.infection
            (; risk=state.risk, infection=Float64(innovation.u < p), error=innovation.error)
        end,
    )
    bridge = ObservationBridge(Dict(:risk => :risk);
        measure = (state, j) -> (y=state.infection, x=state.infection + noise * state.error))
    panel = simulate_observed_panel(cdm, n, length(times); bridge, rng,
                                     baseline=[:risk], timed=[:y, :x])
    outcomes = [Symbol(:y, j) for j in 1:5]
    predictions = [Symbol(:pred, j) for j in 1:5]
    probabilities = [Symbol(:p, j) for j in 1:5]
    oracle = reduce(hcat, (panel.data[y] for y in outcomes))
    data = DataFrame(risk=copy(panel.data[:risk]))
    histories = Vector{Symbol}[]
    for j in 1:5
        x = Symbol(:x, j)
        data[!, x] = panel.data[x]
        # An externally stipulated score, evaluated even when a test is present.
        data[!, predictions[j]] = logistic.(3 .* (data[!, x] .- 0.25))
        if j == 1
            push!(histories, Symbol[])
            data[!, probabilities[j]] = ones(n)
            observed = trues(n)
        else
            # A previous recorded positive is an event in the observed history.
            # Missing and negative remain distinct in the original outcome column.
            lag = Symbol(:recorded_positive, j - 1)
            data[!, lag] = isequal.(data[!, outcomes[j - 1]], 1.0)
            push!(histories, [:risk, lag])
            η = offset .- 0.6 .+ 0.7 .* data.risk .+ 1.1 .* data[!, lag]
            data[!, probabilities[j]] = logistic.(η)
            if mnar
                η .+= 1.5 .* view(oracle, :, j)
            end
            observed = rand(rng, n) .< logistic.(η)
        end
        data[!, outcomes[j]] = apply_observation_mask(view(oracle, :, j), observed)
    end
    mask = observation_mask(Dict(y => data[!, y] for y in outcomes);
                            columns=outcomes, time_indexed=true)
    # Average the transition probability over both risk groups (equally frequent).
    truth = [0.20]
    for t in 1:4
        push!(truth, 0.21 + 0.52 * last(truth))
    end
    return (; data, outcomes, predictions, probabilities, times, histories, mask, oracle, truth)
end

"""Estimate visit prevalences under the survey design or a fitted recording model."""
function ppi_prevalence(study; fitted=false, method=:va_ppi_f)
    observation = fitted ? LogisticObservation(study.histories) : KnownObservation(study.probabilities)
    spec = LongitudinalPPISpec(; study.outcomes, study.predictions, study.times,
                               structurally_observed=[1], target=VisitMeans(), observation,
                               provenance=:synthetic)
    return run_longitudinal_ppi(study.data, spec; method)
end

if abspath(PROGRAM_FILE) == @__FILE__
    survey = ppi_surveillance()
    filtered = ppi_prevalence(survey)
    exact = ppi_prevalence(survey; method=:va_ppi_m)
    fitted = ppi_prevalence(survey; fitted=true)
    println(DataFrame(time=survey.times, truth=survey.truth, wov=filtered.wov,
                      filtered=filtered.estimate, missing_exact=exact.estimate,
                      fitted_filtered=fitted.estimate))
end
