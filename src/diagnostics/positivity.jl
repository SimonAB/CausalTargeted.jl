"""Positivity and clamp diagnostics for continuous MTP grids.

# References

- Petersen et al. (2012), *Stat Methods Med Res* — diagnosing positivity violations
- Díaz et al. (2023), *JASA* — MTPs designed to respect support / positivity
- Hernán & Robins (2020) — textbook treatment of overlap
"""

"""
    positivity_report(data, trt; deltas, stratify_by, lower_q, upper_q, shift_scale, kwargs...) -> DataFrame

Tidy atlas of support / clamp diagnostics across the δ-grid and strata.

Uses `support_diagnostics` and `additive_clamp_diagnostics`.
Statuses: `ok`, `weak_support`, `unsupported_shift`.
"""
function positivity_report(
    data::DataFrame,
    trt::Symbol;
    deltas = default_deltas(),
    stratify_by = resolved_stratify_by(),
    lower_q = mtp_settings().lower_q,
    upper_q = mtp_settings().upper_q,
    shift_scale = mtp_settings().shift_scale,
    min_stratum_n::Int = mtp_settings().min_stratum_n,
    max_stratum_clamp_prop::Real = mtp_settings().max_stratum_clamp_prop,
    min_shift_retention::Real = mtp_settings().min_shift_retention,
)
    df = make_analysis_strata(data, stratify_by)
    pooled = stratify_by !== nothing
    a = Float64.(df[!, trt])
    L, U = exposure_bounds(a, lower_q, upper_q)
    rows = Dict{String, Any}[]
    for stratum in get_target_strata(df)
        stratum_mask = BitVector(string.(df.STRAT) .== stratum)
        for d in deltas
            diag = support_diagnostics(
                df, trt, stratum, stratify_by, lower_q, upper_q, d, shift_scale;
                min_stratum_n = min_stratum_n,
                max_stratum_clamp_prop = max_stratum_clamp_prop,
                min_shift_retention = min_shift_retention,
            )
            req = diag.requested_shift
            add = if isfinite(req)
                additive_clamp_diagnostics(pooled ? a[stratum_mask] : a, req, L, U)
            else
                (clamp = NaN, severity = NaN, effective_shift = NaN, shift_retention = NaN)
            end
            push!(rows, Dict(
                "trt" => string(trt),
                "stratum" => string(stratum),
                "delta" => Float64(d),
                "requested_shift" => req,
                "stratum_n" => diag.stratum_n,
                "stratum_clamp_prop" => diag.stratum_clamp_prop,
                "global_clamp_prop" => diag.global_clamp_prop,
                "effective_shift_mean" => diag.effective_shift_mean,
                "shift_retention" => diag.shift_retention,
                "additive_clamp" => add.clamp,
                "additive_severity" => add.severity,
                "support_status" => diag.support_status,
                "L" => diag.L,
                "U" => diag.U,
            ))
        end
    end
    return DataFrame(rows)
end

function _shift_loss_components(components, policy)
    # Compare achieved changes directly for the published magnitude-only rule.
    # Dividing by sd_scale could round distinct changes to the same value.
    components === (:magnitude,) && return nothing
    if components isa NamedTuple && !isempty(components)
        all(f -> f isa Function, components) ||
            throw(ArgumentError("named loss_components must contain functions"))
        return components
    end
    components isa Tuple{Vararg{Symbol}} && !isempty(components) || throw(ArgumentError(
        "loss_components must be a non-empty tuple of symbols or a named tuple of functions",
    ))
    allunique(components) || throw(ArgumentError("loss_components must be distinct"))
    builtins = (
        magnitude = r -> -abs(r.effective_shift) / policy.sd_scale,
        dispersion = r -> inv(r.relative_ess) - 1,
        burden = r -> r.fraction_shifted * r.delta^2,
        coverage = r -> (1 - r.fraction_shifted)^2,
    )
    for name in components
        haskey(builtins, name) || throw(ArgumentError(
            "unknown loss component $name, expected one of $(keys(builtins))",
        ))
    end
    return NamedTuple{components}(builtins)
end

function _adaptive_shift_loss!(report, candidates, components)
    # Repeated grid entries should not change the scale of any component.
    indices = unique(i -> report.delta[i], candidates)
    fields = [:delta, :effective_shift, :fraction_shifted, :ess, :relative_ess]
    rows = NamedTuple.(eachrow(view(report, indices, fields)))
    losses = zeros(length(rows))
    weights = map(components) do component
        values = map(rows) do row
            value = component(row)
            value isa Real && isfinite(Float64(value)) || throw(ArgumentError(
                "loss components must return finite real values (delta = $(row.delta))",
            ))
            Float64(value)
        end
        if length(components) == 1
            losses .= values
            return 1.0
        end
        lo, hi = extrema(values)
        isapprox(lo, hi; atol = eps(Float64), rtol = sqrt(eps(Float64))) && return 0.0
        # Rescale before squaring deviations so large finite costs do not overflow.
        unit = max(abs(lo), abs(hi))
        values ./= unit
        centre = mean(values)
        scale = std(values; mean = centre)
        losses .+= (values .- centre) ./ scale
        return inv(scale) / unit
    end
    by_delta = Dict(report.delta[indices] .=> losses)
    for i in candidates
        report.selection_loss[i] = by_delta[report.delta[i]]
    end
    return weights
end

function _select_feasible_shifts!(report, components)
    scored = !isnothing(components)
    scored && (report.selection_loss = fill(NaN, nrow(report)))
    results = map((1, -1)) do direction
        candidates = findall(report.eligible .& (direction .* report.effective_shift .> 0))
        isempty(candidates) && return (status = :no_eligible_candidate, weights = nothing)
        weights = scored ? _adaptive_shift_loss!(report, candidates, components) : nothing
        best = if scored
            argmin(i -> (report.selection_loss[i], abs(report.delta[i])), candidates)
        else
            argmax(i -> (abs(report.effective_shift[i]), -abs(report.delta[i])), candidates)
        end
        report.selected[best] = true
        return (status = :selected, weights = weights)
    end
    metadata!(report, "direction_status",
        (increase = results[1].status, decrease = results[2].status); style = :note)
    if scored
        metadata!(report, "loss_weights",
            (increase = results[1].weights, decrease = results[2].weights); style = :note)
    end
    return report
end

"""
    screen_feasible_additive_shifts(data, trt; baseline, policy, deltas,
        min_fraction_shifted, min_relative_ess, loss_components = (:magnitude,),
        method = :adaptive_normalisation, folds, learners_trt, rng) -> DataFrame

Screen a grid of nominal shifts (`delta`, in fixed SD units) for a
`FeasibleAdditiveShiftPolicy`. Supply complete exposure and adjustment columns,
with `baseline = Symbol[]` for an intercept-only exposure model. Reuse one
exposure model per fold and pool uncapped Gaussian density ratios evaluated at
the original held-out exposures and covariates.

Rows follow the supplied grid and report `effective_shift` (signed mean change
on the exposure scale), `fraction_shifted`, `ess`, `relative_ess = ess / n`,
`eligible` and `selected`. Both minima are inclusive and must lie in `[0, 1]`.
If the ratios are unrepresentable or all zero, ESS is `NaN` and the shift is
ineligible. The default `loss_components = (:magnitude,)` selects the largest
absolute achieved mean change in each direction. Break ties by smaller
absolute `delta` and exclude zero achieved shifts from selection.
Read `metadata(report, "direction_status")` for the
`increase` and `decrease` statuses (`:selected` or `:no_eligible_candidate`).

Choose a tuple of distinct components from `:magnitude` (negative absolute
achieved shift in SD units), `:dispersion` (`1 / relative_ess - 1`), `:burden`
(`fraction_shifted * delta^2`) and `:coverage` (`(1 - fraction_shifted)^2`).
Alternatively, supply a named tuple of functions returning finite real losses
from the diagnostic fields `delta`, `effective_shift`, `fraction_shifted`,
`ess` and `relative_ess`.

With multiple components, `method = :adaptive_normalisation` minimises the
sum of losses standardised across distinct eligible nonzero shifts within
each direction. A single component is minimised without standardisation.
Only non-default component specifications add `selection_loss` (`NaN` for
unscored rows) and `metadata(report, "loss_weights")` (inverse sample SDs,
zero for constant terms, one for a single term, `nothing` for an empty direction).

ESS measures weight concentration as an overlap diagnostic. Choosing a policy
from the data raises a separate inference question from estimating the effect
of a prespecified policy.
"""
function screen_feasible_additive_shifts(
    data::DataFrame,
    trt::Symbol;
    baseline::Vector{Symbol},
    policy::FeasibleAdditiveShiftPolicy,
    deltas,
    min_fraction_shifted::Real,
    min_relative_ess::Real,
    loss_components = (:magnitude,),
    method::Symbol = :adaptive_normalisation,
    folds::Int = mtp_settings().folds,
    learners_trt = DEFAULT_SL_LEARNERS,
    rng::AbstractRNG = StableRNG(42),
)
    0 <= min_fraction_shifted <= 1 || throw(ArgumentError("min_fraction_shifted must lie in [0, 1]"))
    0 <= min_relative_ess <= 1 || throw(ArgumentError("min_relative_ess must lie in [0, 1]"))
    method === :adaptive_normalisation || throw(ArgumentError(
        "unknown method $method, expected :adaptive_normalisation",
    ))
    components = _shift_loss_components(loss_components, policy)
    grid = collect(Float64, deltas)
    isempty(grid) && throw(ArgumentError("deltas must contain at least one candidate"))
    steps = _policy_requested_shift.(Ref(policy), grid)
    n = nrow(data)
    2 <= folds <= n || throw(ArgumentError("folds must be between 2 and the number of rows"))
    n - cld(n, folds) >= 2 || throw(ArgumentError("each fold needs at least two training rows"))
    adjust = filter(!=(trt), unique(baseline))
    _validate_requested_columns(data, vcat([trt], adjust))
    exposure = data[!, trt]
    all(x -> x isa Real && !(x isa Bool) && isfinite(Float64(x)), exposure) ||
        throw(ArgumentError("exposure :$trt must contain finite numeric values"))
    a = collect(Float64, exposure)
    model = fit_exposure_density(
        data, trt, adjust, folds, rng;
        learners = learners_trt, treatment_values = a,
    )
    fold_predictions = map(model.fold_models, model.fold_test_idx) do fit, test_idx
        train_idx = _complement_indices(n, test_idx)
        μ_train = predict_super_learner(fit, model.W[train_idx, :])
        μ_test = predict_super_learner(fit, model.W[test_idx, :])
        σ = robust_residual_sd(a[train_idx] .- μ_train)
        return (; test_idx, a_test = view(a, test_idx), μ_test, σ)
    end

    weights = Vector{Float64}(undef, n)
    rows = map(grid, steps) do delta, step
        changes = apply_policy_values(a, delta, policy) .- a
        effective_shift = mean(changes)
        fraction_shifted = count(!iszero, changes) / n
        ess = try
            for fold in fold_predictions
                weights[fold.test_idx] = _feasible_gaussian_ratio(
                    fold.a_test, fold.μ_test, fold.σ, policy, step, nothing;
                    weight_truncation = false,
                )
            end
            max_weight = maximum(weights)
            if 0 < max_weight < Inf
                # ESS is scale invariant. Rescale the pooled weights to avoid overflow.
                weights ./= max_weight
                sum(weights)^2 / sum(abs2, weights)
            else
                NaN
            end
        catch err
            err isa DomainError || rethrow()
            NaN
        end
        relative_ess = ess / n
        eligible = fraction_shifted >= min_fraction_shifted && relative_ess >= min_relative_ess
        return (; delta, effective_shift, fraction_shifted, ess, relative_ess, eligible, selected = false)
    end
    return _select_feasible_shifts!(DataFrame(rows), components)
end

"""
    positivity_markdown(report::DataFrame; title) -> String

Compact markdown summary of a [`positivity_report`](@ref) table.
"""
function positivity_markdown(report::DataFrame; title::AbstractString = "Positivity / clamp atlas")
    isempty(report) && return "# $title\n\n(no rows)\n"
    n_ok = count(==("ok"), string.(report.support_status))
    n_weak = count(==("weak_support"), string.(report.support_status))
    n_bad = count(==("unsupported_shift"), string.(report.support_status))
    io = IOBuffer()
    println(io, "# $title\n")
    println(io, "| status | n |")
    println(io, "|--------|---|")
    println(io, "| ok | $n_ok |")
    println(io, "| weak_support | $n_weak |")
    println(io, "| unsupported_shift | $n_bad |")
    println(io)
    weak = report[string.(report.support_status) .!= "ok", :]
    if nrow(weak) > 0
        println(io, "## Non-ok cells (sample)\n")
        println(io, "| delta | stratum | status | clamp | retention |")
        println(io, "|-------|---------|--------|-------|-----------|")
        for r in eachrow(first(weak, min(20, nrow(weak))))
            println(io, "| ", r.delta, " | ", r.stratum, " | ", r.support_status, " | ",
                round(Float64(coalesce(r.stratum_clamp_prop, NaN)); digits = 3), " | ",
                round(Float64(coalesce(r.shift_retention, NaN)); digits = 3), " |")
        end
    end
    return String(take!(io))
end

"""
    attach_positivity_summary!(grid, report) -> DataFrame

Left-join key positivity columns onto an MTP grid by `delta` and `stratum`.
"""
function attach_positivity_summary!(grid::DataFrame, report::DataFrame)
    isempty(report) && return grid
    keep = [
        "support_status", "stratum_clamp_prop", "shift_retention",
        "requested_shift", "stratum_n",
    ]
    for c in keep
        c in names(report) || continue
        lookup = Dict{Tuple{Float64, String}, Any}()
        for r in eachrow(report)
            lookup[(Float64(r.delta), string(r.stratum))] = r[c]
        end
        grid[!, Symbol(c)] = [
            get(lookup, (Float64(d), string(s)), missing)
            for (d, s) in zip(grid.delta, grid.stratum)
        ]
    end
    return grid
end
