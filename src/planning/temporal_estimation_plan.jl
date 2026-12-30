const _SelectionCertT = CausalDynamics.SelectionCertificate
const _TransitionSpecT = CausalDynamics.TransitionPanelSpec

"""
    EstimationPlan

CausalTargeted plan linking temporal identification to an estimation engine
and wide-panel column names.
"""
struct EstimationPlan
    engine::Symbol
    treatment::Symbol
    outcome::Symbol
    presence_col::Union{Nothing, Symbol}
    intensity_col::Union{Nothing, Symbol}
    family_outcome::Union{Nothing, Symbol}
    baseline::Vector{Symbol}
    query::TemporalEffectQuery
    identifiable::Bool
    strategy::Symbol
    adjustment_columns::Vector{Symbol}
    missing_columns::Vector{Symbol}
    min_complete_n::Union{Nothing, Int}
    estimability::Union{Nothing, Symbol}
    missingness_note::String
    capture_conditioned::Bool
    handle_missing::Symbol
    weight_truncation::Union{Nothing, Bool}
    selection_certificate::Union{Nothing, _SelectionCertT}
end

function EstimationPlan(
    engine::Symbol,
    treatment::Symbol,
    outcome::Symbol,
    baseline::Vector{Symbol},
    query::TemporalEffectQuery,
    identifiable::Bool,
    strategy::Symbol,
    adjustment_columns::Vector{Symbol},
    missing_columns::Vector{Symbol};
    presence_col::Union{Nothing, Symbol} = nothing,
    intensity_col::Union{Nothing, Symbol} = nothing,
    family_outcome::Union{Nothing, Symbol} = nothing,
    min_complete_n::Union{Nothing, Int} = nothing,
    estimability::Union{Nothing, Symbol} = nothing,
    missingness_note::String = "",
    capture_conditioned::Bool = false,
    handle_missing::Symbol = :drop,
    weight_truncation::Union{Nothing, Bool} = nothing,
    selection_certificate::Union{Nothing, _SelectionCertT} = nothing,
)
    handle_missing in (:drop, :ipcw, :impute, :ipcw_impute) || throw(ArgumentError(
        "handle_missing must be :drop, :ipcw, :impute, or :ipcw_impute; got :$handle_missing",
    ))
    return EstimationPlan(
        engine, treatment, outcome, presence_col, intensity_col, family_outcome,
        baseline, query, identifiable, strategy,
        adjustment_columns, missing_columns,
        min_complete_n, estimability, missingness_note, capture_conditioned,
        handle_missing, weight_truncation, selection_certificate,
    )
end

function Base.show(io::IO, plan::EstimationPlan)
    hurdle = plan.presence_col !== nothing ? ", hurdle" : ""
    fam = plan.family_outcome === nothing ? "" : ", family=$(plan.family_outcome)"
    sel = plan.selection_certificate === nothing ? "" :
        ", selection=:$(plan.selection_certificate.status)"
    miss = plan.handle_missing === :drop ? "" : ", handle_missing=:$(plan.handle_missing)"
    power = plan.estimability === :underpowered ? " [underpowered]" :
        plan.estimability === :empty ? " [empty]" :
        plan.estimability === :structural_skip ? " [structural_skip]" : ""
    print(io, "EstimationPlan(", plan.engine, ", ",
        plan.treatment, " → ", plan.outcome, hurdle, fam,
        ", baseline=", length(plan.baseline), " cols", sel, miss,
        plan.identifiable ? "" : " [not identifiable]", power, ")")
end

"""Map planner outcome kind to CausalTargeted `family_outcome` hint."""
function _family_outcome_for_spec(
    spec::NodeOutcomeSpec;
    count_family::Symbol = :negbin,
)
    if spec.kind == CausalDynamics.binary
        return :binomial
    elseif spec.kind == CausalDynamics.count_outcome
        count_family in (:poisson, :negbin) || throw(ArgumentError(
            "count_family must be :poisson or :negbin; got $count_family",
        ))
        return count_family
    end
    return nothing
end

"""
    _targeted_engine_for_query(query, discrete_treatment, outcome_spec) -> Symbol

Choose a default CausalTargeted runner symbol for a temporal query.
"""
function _targeted_engine_for_query(
    query::TemporalEffectQuery,
    discrete_treatment::Bool,
    outcome_spec::NodeOutcomeSpec,
)
    if outcome_spec.kind == CausalDynamics.hurdle
        return :two_part_discrete_lmtp
    end
    if query.t_treat == query.t_outcome
        return discrete_treatment ? :discrete_lmtp : :lmtp_grid
    end
    if query.treatment == query.outcome && query.t_treat < query.t_outcome
        return :sequential_lmtp
    end
    return :lmtp_grid
end

function _validate_selection_certificate(
    cert::_SelectionCertT,
    treatment::Union{Nothing, Symbol} = nothing,
    outcome::Union{Nothing, Symbol} = nothing,
)
    cert.recoverable || throw(ArgumentError(
        "SelectionCertificate is not recoverable (status=:$(cert.status)); " *
        "refusing estimation to avoid unrecoverable selection bias: $(cert.note)",
    ))
    if treatment !== nothing && hasproperty(cert, :treatment) && cert.treatment !== nothing &&
       cert.treatment !== treatment
        throw(ArgumentError(
            "SelectionCertificate treatment :$(cert.treatment) does not match plan treatment :$treatment; " *
            "refusing to reuse a certificate across mismatched queries.",
        ))
    end
    if outcome !== nothing && hasproperty(cert, :outcome) && cert.outcome !== nothing &&
       cert.outcome !== outcome
        throw(ArgumentError(
            "SelectionCertificate outcome :$(cert.outcome) does not match plan outcome :$outcome; " *
            "refusing to reuse a certificate across mismatched queries.",
        ))
    end
    return cert
end

function _merge_selection_adjustment(
    inputs,
    cert::_SelectionCertT,
    skip::AbstractVector{Symbol},
)
    omit = Set{Symbol}(skip)
    avail = inputs.available_columns
    adj_cols = copy(inputs.adjustment_columns)
    miss_cols = copy(inputs.missing_columns)
    for col in cert.adjustment_set
        col in omit && continue
        if col in avail
            col in adj_cols || push!(adj_cols, col)
        else
            col in miss_cols || push!(miss_cols, col)
        end
    end
    return merge(inputs, (;
        adjustment_columns = adj_cols,
        missing_columns = miss_cols,
    ))
end

"""
    plan_targeted_estimation(unrolling, query, column_names; ...) -> EstimationPlan

Use CausalDynamics temporal identification and wide-panel mapping to prepare an
[`EstimationPlan`](@ref) for a CausalTargeted engine.

For same-time contrasts, `discrete_treatment=true` selects `:discrete_lmtp`
and `false` selects `:lmtp_grid`. A query on the same node at later times
selects `:sequential_lmtp`. Other queries select `:lmtp_grid`.

`outcome_specs` maps DAG nodes to CausalDynamics `NodeOutcomeSpec` values.
Hurdle outcomes select `:two_part_discrete_lmtp` and populate `presence_col`
and `intensity_col`. Binary outcomes use `:binomial`, and count outcomes use
`:negbin` by default or `count_family = :poisson`.

Pass `selection_certificate` (`_SelectionCertT`) to gate on
Bareinboim–Pearl selection recoverability: non-recoverable certificates throw an
`ArgumentError`, while recoverable certificates propagate `cert.adjustment_set`,
`handle_missing = :ipcw`, and `weight_truncation = false` so
[`run_estimation_plan`](@ref) computes analytic IPCW EIF variance automatically.

Pass `data` as a wide table to attach complete-case support using `min_n` as
the threshold. `missingness`, `skip`, and `name_fn` control identification
and panel column mapping.
"""
function plan_targeted_estimation(
    unrolling::TemporalUnrolling,
    query::TemporalEffectQuery,
    column_names;
    missingness = nothing,
    skip::AbstractVector{Symbol} = Symbol[],
    name_fn = panel_column_name,
    discrete_treatment::Bool = true,
    outcome_specs::Dict{Symbol, NodeOutcomeSpec} = Dict{Symbol, NodeOutcomeSpec}(),
    count_family::Symbol = :negbin,
    data = nothing,
    min_n::Int = 10,
    selection_certificate::Union{Nothing, _SelectionCertT} = nothing,
    handle_missing::Union{Nothing, Symbol} = nothing,
    weight_truncation::Union{Nothing, Bool} = nothing,
)
    if selection_certificate !== nothing
        _validate_selection_certificate(selection_certificate, query.treatment, query.outcome)
    end
    inputs = CausalDynamics.resolve_panel_query(
        unrolling, query, column_names; missingness, skip, name_fn, outcome_specs,
    )
    if selection_certificate !== nothing
        inputs = _merge_selection_adjustment(inputs, selection_certificate, skip)
    end
    engine = _targeted_engine_for_query(inputs.query, discrete_treatment, inputs.outcome_spec)
    family_outcome = _family_outcome_for_spec(inputs.outcome_spec; count_family)
    support = CausalDynamics.panel_query_support(inputs; data, min_n)
    if selection_certificate !== nothing && isempty(support.missingness_note) && !isempty(selection_certificate.note)
        support = merge(support, (; missingness_note = selection_certificate.note))
    end
    eff_handle_missing = if selection_certificate !== nothing
        hm = something(handle_missing, :ipcw)
        hm in (:ipcw, :ipcw_impute) || throw(ArgumentError(
            "selection_certificate requires handle_missing = :ipcw or :ipcw_impute; got :$hm",
        ))
        hm
    else
        something(handle_missing, :drop)
    end
    eff_weight_truncation = selection_certificate !== nothing ?
        something(weight_truncation, false) :
        weight_truncation
    return EstimationPlan(
        engine, inputs.treatment, inputs.outcome, inputs.adjustment_columns, inputs.query,
        inputs.result.identifiable, inputs.result.strategy,
        inputs.adjustment_columns, inputs.missing_columns;
        presence_col = inputs.presence_col,
        intensity_col = inputs.intensity_col,
        family_outcome,
        support...,
        handle_missing = eff_handle_missing,
        weight_truncation = eff_weight_truncation,
        selection_certificate = selection_certificate,
    )
end

"""
    plan_selection_estimation(unrolling, query, column_names, cert; kwargs...) -> EstimationPlan
    plan_selection_estimation(treatment, outcome, column_names, cert; baseline=Symbol[], ...) -> EstimationPlan

Gate estimation on a `_SelectionCertT` and construct an
[`EstimationPlan`](@ref) wired for IPCW estimation with analytic EIF variance.

Throws an `ArgumentError` if `!cert.recoverable`. When `cert.recoverable`,
propagates `cert.adjustment_set` into `baseline`, sets `handle_missing = :ipcw`,
and sets `weight_truncation = false` (unless overridden).
"""
function plan_selection_estimation(
    unrolling::TemporalUnrolling,
    query::TemporalEffectQuery,
    column_names,
    cert::_SelectionCertT;
    kwargs...,
)
    return plan_targeted_estimation(
        unrolling, query, column_names;
        selection_certificate = cert,
        kwargs...,
    )
end

function plan_selection_estimation(
    treatment::Symbol,
    outcome::Symbol,
    column_names,
    cert::_SelectionCertT;
    baseline::AbstractVector{Symbol} = Symbol[],
    discrete_treatment::Bool = true,
    family_outcome::Union{Nothing, Symbol} = nothing,
    presence_col::Union{Nothing, Symbol} = nothing,
    intensity_col::Union{Nothing, Symbol} = nothing,
    handle_missing::Symbol = :ipcw,
    weight_truncation::Bool = false,
    data = nothing,
    min_n::Int = 10,
    identifiable::Bool = true,
    strategy::Symbol = :selection_ipcw,
)
    _validate_selection_certificate(cert, treatment, outcome)
    handle_missing in (:ipcw, :ipcw_impute) || throw(ArgumentError(
        "plan_selection_estimation requires handle_missing = :ipcw or :ipcw_impute; got :$handle_missing",
    ))
    avail = Set{Symbol}(Symbol.(column_names))
    combined_adj = unique(vcat(collect(Symbol, baseline), cert.adjustment_set))
    present = Symbol[c for c in combined_adj if c in avail]
    missing_cols = Symbol[c for c in combined_adj if !(c in avail)]

    engine = if presence_col !== nothing && intensity_col !== nothing
        :two_part_discrete_lmtp
    elseif discrete_treatment
        :discrete_lmtp
    else
        :lmtp_grid
    end

    min_complete_n = nothing
    estimability = nothing
    missingness_note = cert.note
    if !(treatment in avail)
        estimability = :structural_skip
        missingness_note = "treatment column :$treatment absent from data"
    elseif !(outcome in avail)
        estimability = :structural_skip
        missingness_note = "outcome column :$outcome absent from data"
    elseif engine === :two_part_discrete_lmtp && !(presence_col in avail)
        estimability = :structural_skip
        missingness_note = "presence column :$presence_col absent from data"
    end

    if data !== nothing && estimability !== :structural_skip
        analysis_cols = unique(vcat(
            [treatment, outcome],
            present,
            presence_col === nothing ? Symbol[] : [presence_col],
            intensity_col === nothing ? Symbol[] : [intensity_col],
        ))
        sup = CausalDynamics.identification_support(data, analysis_cols; min_n = min_n)
        min_complete_n = sup.min_complete_n
        estimability = sup.estimability
    end

    query = TemporalEffectQuery(treatment, outcome, 1, 1)
    return EstimationPlan(
        engine, treatment, outcome, present, query,
        identifiable, strategy, present, missing_cols;
        presence_col = presence_col,
        intensity_col = intensity_col,
        family_outcome = family_outcome,
        min_complete_n = min_complete_n,
        estimability = estimability,
        missingness_note = missingness_note,
        capture_conditioned = false,
        handle_missing = handle_missing,
        weight_truncation = weight_truncation,
        selection_certificate = cert,
    )
end

"""
    plan_session_estimation(unrolling, query, session, column_names; measured_at=Dict(), kwargs...) -> EstimationPlan

Like [`plan_targeted_estimation`](@ref) for a **single session slice** from long
capture data. When `query.t_outcome != session`, runs
`CausalDynamics.check_time_resolution` and warns if resolution mismatches.

Pass `data=` as the **session slice** (see `CausalDynamics.session_slice`), not
the full long panel.
"""
function plan_session_estimation(
    unrolling::TemporalUnrolling,
    query::TemporalEffectQuery,
    session::Integer,
    column_names;
    measured_at::AbstractDict{Symbol, Int} = Dict{Symbol, Int}(),
    kwargs...,
)
    session = Int(session)
    if query.t_outcome != session
        mat = isempty(measured_at) ?
            Dict(query.outcome => session) :
            merge(Dict(query.outcome => session), measured_at)
        issues = CausalDynamics.check_time_resolution(query, mat; warn = false)
        if !isempty(issues)
            @warn "plan_session_estimation: query time $(query.t_outcome) " *
                  "≠ slice session $session ($(issues[1].message))"
        end
    end
    return plan_targeted_estimation(unrolling, query, column_names; kwargs...)
end
