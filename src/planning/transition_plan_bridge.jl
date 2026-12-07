"""Δt-aware transition-panel planning bridge from `_TransitionSpecT`."""

"""
    TransitionEstimationPlan

Targeted or hierarchical estimation plan built from a
`_TransitionSpecT` and longitudinal panel data.

`build_transition_rows` maps `spec.id_col` to `:id` and emits `:delta_t`,
`<state>_prev`, `<state>`, and `spec.static_cols` in `data`.
"""
struct TransitionEstimationPlan
    spec::_TransitionSpecT
    engine::Symbol
    treatment::Symbol
    outcome::Symbol
    adjustment_columns::Vector{Symbol}
    cluster_col::Union{Nothing, Symbol}
    source_id_col::Symbol
    dt_col::Symbol
    offset_col::Union{Nothing, Symbol}
    lag::Int
    data::DataFrame
    n_units::Int
    n_transitions::Int
    skipped_gaps::Int
    irregular_gaps::Bool
    identifiable::Bool
    strategy::Symbol
    handle_missing::Symbol
    weight_truncation::Union{Nothing, Bool}
    selection_certificate::Union{Nothing, _SelectionCertT}
    runner_kwargs::NamedTuple
end

function Base.show(io::IO, plan::TransitionEstimationPlan)
    clust = plan.cluster_col === nothing ? "unclustered" : "cluster=:$(plan.cluster_col)"
    off = plan.offset_col === nothing ? "" : ", offset=:$(plan.offset_col)"
    print(
        io,
        "TransitionEstimationPlan(", plan.engine, ", ",
        plan.treatment, " → ", plan.outcome,
        ", transitions=", plan.n_transitions,
        " (", plan.n_units, " units), ",
        clust, ", dt=:$(plan.dt_col)", off,
        ", covariates=", length(plan.adjustment_columns),
        plan.identifiable ? "" : " [not identifiable]",
        ")",
    )
end

function _normalize_transition_engine(engine::Symbol)
    if engine in (:discrete_lmtp, :run_discrete_lmtp_contrast)
        return :discrete_lmtp
    elseif engine in (:bayesian_cluster_hurdle, :fit_bayesian_cluster_hurdle)
        return :bayesian_cluster_hurdle
    elseif engine in (:cluster_permutation, :cluster_permutation_contrast)
        return :cluster_permutation
    else
        throw(ArgumentError(
            "unsupported transition engine :$engine; expected :discrete_lmtp, " *
            ":bayesian_cluster_hurdle, or :cluster_permutation",
        ))
    end
end

function _empty_transition_dataframe(spec::_TransitionSpecT)
    df = DataFrame(
        id = Any[],
        time_prev = Any[],
        time_curr = Any[],
        delta_t = Int[],
        transition_index = Int[],
    )
    for col in spec.static_cols
        df[!, col] = Any[]
    end
    for col in spec.state_cols
        df[!, Symbol(col, "_prev")] = Any[]
    end
    for col in spec.state_cols
        df[!, col] = Any[]
    end
    return df
end

function _resolve_transition_column(
    spec::_TransitionSpecT,
    trans_df::DataFrame,
    sym::Symbol,
    lag::Int,
    role::Symbol,
)
    col = if role === :outcome
        sym
    elseif sym in spec.static_cols || lag == 0
        sym
    elseif lag == 1
        Symbol(sym, "_prev")
    else
        Symbol(sym, "_lag", lag)
    end
    col in propertynames(trans_df) || throw(ArgumentError(
        "resolved $role column :$col (from :$sym, lag=$lag) is not present in " *
        "transition rows; include :$sym in spec.state_cols or spec.static_cols",
    ))
    return col
end

function _compute_log_dt_column(trans_df::DataFrame, dt_col::Symbol)
    nrow(trans_df) == 0 && return Float64[]
    dts = trans_df[!, dt_col]
    out = Vector{Float64}(undef, length(dts))
    @inbounds for i in eachindex(dts)
        v = dts[i]
        (!ismissing(v) && v isa Real && isfinite(v) && v > 0) || throw(ArgumentError(
            "log.(Δt) effort offset requires strictly positive finite values in :$dt_col; " *
            "got $(repr(v)) at transition row $i",
        ))
        out[i] = log(Float64(v))
    end
    return out
end

"""
    plan_transition_estimation(spec::_TransitionSpecT, df::AbstractDataFrame; ...) -> TransitionEstimationPlan

Build pooled irregular-transition rows from `df` via
`CausalDynamics.build_transition_rows(df, spec)`, map temporal adjustment
columns via `CausalDynamics.transition_adjustment_columns` when `dag` is
supplied, and wire `dt_col` (`:delta_t`), `log.(Δt)` effort offset, and
unit-level clustering (`:id`, mapped from `spec.id_col`) into a
[`TransitionEstimationPlan`](@ref).

Supported `engine` targets (executed by [`run_estimation_plan`](@ref)):

- `:discrete_lmtp` (default): calls [`run_discrete_lmtp_contrast`](@ref) (or
  [`run_discrete_lmtp`](@ref) when `policy` is supplied) with `baseline`
  including `:delta_t` (or `log_delta_t` when `dt_transform = :log`) and
  `cluster = :id` when `cluster_by_unit = true`.
- `:bayesian_cluster_hurdle`: calls [`fit_bayesian_cluster_hurdle`](@ref) with
  `cluster = :id` and `offset = :log_delta_t` (`effort_offset = true` by default).
- `:cluster_permutation`: calls [`cluster_permutation_contrast`](@ref) with
  `cluster = :id` and `covariates` including `:delta_t` when irregular.
"""
function plan_transition_estimation(
    spec::_TransitionSpecT,
    df::AbstractDataFrame;
    treatment::Symbol,
    outcome::Symbol,
    dag::Union{Nothing, CausalDynamics.TemporalDAGSpec} = nothing,
    lag::Int = 1,
    skip::AbstractVector{Symbol} = Symbol[],
    baseline::AbstractVector{Symbol} = Symbol[],
    engine::Symbol = :discrete_lmtp,
    cluster_by_unit::Bool = true,
    dt_col::Symbol = :delta_t,
    offset_col::Union{Nothing, Symbol} = nothing,
    effort_offset::Union{Nothing, Bool} = nothing,
    include_dt::Union{Nothing, Bool} = nothing,
    dt_transform::Symbol = :raw,
    treatment_col::Union{Nothing, Symbol} = nothing,
    outcome_col::Union{Nothing, Symbol} = nothing,
    selection_certificate::Union{Nothing, _SelectionCertT} = nothing,
    handle_missing::Union{Nothing, Symbol} = nothing,
    weight_truncation::Union{Nothing, Bool} = nothing,
    runner_kwargs...,
)
    lag >= 0 || throw(ArgumentError("lag must be ≥ 0, got $lag"))
    dt_transform in (:raw, :log) || throw(ArgumentError(
        "dt_transform must be :raw or :log; got :$dt_transform",
    ))
    eff_engine = _normalize_transition_engine(engine)
    if !cluster_by_unit && eff_engine in (:bayesian_cluster_hurdle, :cluster_permutation)
        throw(ArgumentError(
            "transition engine :$eff_engine requires cluster_by_unit=true",
        ))
    end
    if selection_certificate !== nothing
        _validate_selection_certificate(selection_certificate)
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

    panel = CausalDynamics.build_transition_rows(df, spec)
    trans_df = panel.n_transitions > 0 ?
        DataFrame(panel.rows) :
        _empty_transition_dataframe(spec)

    if dt_col !== :delta_t
        dt_col in propertynames(trans_df) && throw(ArgumentError(
            "dt_col :$dt_col collides with an existing transition panel column",
        ))
        trans_df[!, dt_col] = copy(trans_df[!, :delta_t])
    end

    has_irregular = if panel.n_transitions > 0
        dts = trans_df[!, dt_col]
        length(unique(dts)) > 1 || any(dt -> dt != 1, dts)
    else
        false
    end

    trt_col = treatment_col === nothing ?
        _resolve_transition_column(spec, trans_df, treatment, lag, :treatment) :
        treatment_col
    out_col = outcome_col === nothing ?
        _resolve_transition_column(spec, trans_df, outcome, lag, :outcome) :
        outcome_col
    trt_col in propertynames(trans_df) || throw(ArgumentError(
        "treatment_col :$trt_col not found in transition panel",
    ))
    out_col in propertynames(trans_df) || throw(ArgumentError(
        "outcome_col :$out_col not found in transition panel",
    ))

    cluster_col = cluster_by_unit ? :id : nothing
    use_effort_offset = effort_offset !== nothing ? effort_offset :
        (eff_engine === :bayesian_cluster_hurdle)
    eff_offset_col = if use_effort_offset || dt_transform === :log
        col = something(offset_col, :log_delta_t)
        col in propertynames(trans_df) && throw(ArgumentError(
            "offset_col :$col collides with an existing transition panel column",
        ))
        trans_df[!, col] = _compute_log_dt_column(trans_df, dt_col)
        col
    else
        nothing
    end

    identifiable = true
    strategy = :unspecified
    mapped_adj = if dag !== nothing
        T_win = max(2, lag + 1)
        unrolling = CausalDynamics.unroll_temporal_dag(dag, T_win)
        query = CausalDynamics.TemporalEffectQuery(treatment, outcome, T_win - lag, T_win)
        id_res = CausalDynamics.identify(unrolling, query)
        identifiable = id_res.identifiable
        strategy = id_res.strategy
        cols = CausalDynamics.transition_adjustment_columns(
            dag, treatment, outcome, panel;
            lag = lag, skip = skip,
        )
        if include_dt === true && identifiable && !(:delta_t in cols) && !(:delta_t in skip)
            push!(cols, :delta_t)
        elseif include_dt === false
            filter!(!=(:delta_t), cols)
        end
        cols
    else
        cols = collect(Symbol, baseline)
        add_dt = include_dt === nothing ? has_irregular : include_dt
        if add_dt && !(:delta_t in cols) && !(:delta_t in skip)
            push!(cols, :delta_t)
        end
        cols
    end

    combined = copy(mapped_adj)
    for c in baseline
        c in combined || push!(combined, c)
    end
    if selection_certificate !== nothing
        for c in selection_certificate.adjustment_set
            c in skip && continue
            c in combined || push!(combined, c)
        end
    end

    adj_cols = Symbol[]
    for c in combined
        mapped = c === :delta_t ? dt_col : c
        if use_effort_offset && (mapped === dt_col || mapped === eff_offset_col)
            continue
        end
        if !use_effort_offset && dt_transform === :log && mapped === dt_col
            mapped = eff_offset_col
        end
        if mapped === trt_col || mapped === out_col || mapped === cluster_col
            continue
        end
        mapped in adj_cols || push!(adj_cols, mapped)
    end

    missing_adj = Symbol[c for c in adj_cols if !(c in propertynames(trans_df))]
    isempty(missing_adj) || throw(ArgumentError(
        "Mapped adjustment column(s) $(join(string.(missing_adj), ", ")) missing from " *
        "transition panel; include them in TransitionPanelSpec state_cols/static_cols or skip them",
    ))

    return TransitionEstimationPlan(
        spec,
        eff_engine,
        trt_col,
        out_col,
        adj_cols,
        cluster_col,
        spec.id_col,
        dt_col,
        use_effort_offset ? eff_offset_col : nothing,
        lag,
        trans_df,
        panel.n_units,
        panel.n_transitions,
        panel.skipped_gaps,
        has_irregular,
        identifiable,
        strategy,
        eff_handle_missing,
        eff_weight_truncation,
        selection_certificate,
        NamedTuple(runner_kwargs),
    )
end

"""
    run_estimation_plan(plan::TransitionEstimationPlan; on_unidentified=:refuse, kwargs...)

Execute a [`TransitionEstimationPlan`](@ref) produced by
[`plan_transition_estimation`](@ref) against its built Δt-aware transition panel:

- `:discrete_lmtp`: calls [`run_discrete_lmtp_contrast`](@ref) (when `arm_hi`,
  `arm_ref`, and `levels` are passed) or [`run_discrete_lmtp`](@ref) (when
  `policy` is passed), passing `baseline = plan.adjustment_columns` and
  `cluster = plan.cluster_col`.
- `:bayesian_cluster_hurdle`: calls [`fit_bayesian_cluster_hurdle`](@ref) with
  `cluster = plan.cluster_col`, `offset = plan.offset_col` (`log.(Δt)`), and
  `prior`.
- `:cluster_permutation`: calls [`cluster_permutation_contrast`](@ref) with
  `cluster = plan.cluster_col`, `covariates = plan.adjustment_columns`, `arm_hi`,
  and `arm_ref`.
"""
function run_estimation_plan(
    plan::TransitionEstimationPlan;
    on_unidentified::Symbol = :refuse,
    kwargs...,
)
    on_unidentified in (:refuse, :exploratory) || throw(ArgumentError(
        "on_unidentified must be :refuse or :exploratory; got :$on_unidentified",
    ))
    if !plan.identifiable
        if on_unidentified === :refuse
            throw(ArgumentError(
                "TransitionEstimationPlan is not graphically identifiable " *
                "(strategy=$(plan.strategy)); refusing to estimate. Pass " *
                "`on_unidentified = :exploratory` to override.",
            ))
        end
        @warn("TransitionEstimationPlan not graphically identifiable; running as exploratory: $plan")
    end
    if plan.selection_certificate !== nothing && !plan.selection_certificate.recoverable
        throw(ArgumentError(
            "SelectionCertificate is not recoverable (status=:" *
            "$(plan.selection_certificate.status)); refusing to estimate: " *
            "$(plan.selection_certificate.note)",
        ))
    end
    plan.n_transitions > 0 || throw(ArgumentError(
        "TransitionEstimationPlan has 0 transitions (skipped_gaps=$(plan.skipped_gaps))",
    ))

    merged_kw = merge(plan.runner_kwargs, NamedTuple(kwargs))
    if plan.engine === :discrete_lmtp
        opts = recommend_run_options(
            nrow(plan.data);
            engine = :discrete_lmtp,
            outcome = plan.data[!, plan.outcome],
        )
        folds = get(merged_kw, :folds, opts.folds)
        learners_outcome = get(merged_kw, :learners_outcome, opts.learners_outcome)
        rng = get(merged_kw, :rng, StableRNG(1))
        extra = (; (
            k => v for (k, v) in pairs(merged_kw)
            if !(k in (:arm_hi, :arm_ref, :levels, :policy, :folds, :learners_outcome, :rng))
        )...)
        missing_kw = plan.handle_missing === :drop ? NamedTuple() :
            (handle_missing = plan.handle_missing,)
        trunc_kw = plan.weight_truncation === nothing ? NamedTuple() :
            (weight_truncation = plan.weight_truncation,)
        shared = merge((;
            baseline = plan.adjustment_columns,
            cluster = plan.cluster_col,
            folds = folds,
            learners_outcome = learners_outcome,
            rng = rng,
        ), missing_kw, trunc_kw, extra)

        arm_hi = get(merged_kw, :arm_hi, nothing)
        arm_ref = get(merged_kw, :arm_ref, nothing)
        levels = get(merged_kw, :levels, nothing)
        policy = get(merged_kw, :policy, nothing)

        raw_res = if arm_hi !== nothing && arm_ref !== nothing
            levels === nothing && throw(ArgumentError(
                "run_estimation_plan for :discrete_lmtp transition contrast requires levels",
            ))
            run_discrete_lmtp_contrast(
                plan.data, plan.treatment, plan.outcome;
                arm_hi = arm_hi,
                arm_ref = arm_ref,
                levels = levels,
                shared...,
            )
        elseif policy !== nothing
            run_discrete_lmtp(
                plan.data, plan.treatment, plan.outcome;
                policy = policy,
                shared...,
            )
        else
            throw(ArgumentError(
                "run_estimation_plan for :discrete_lmtp transition plan requires " *
                "arm_hi/arm_ref/levels or policy",
            ))
        end

        identification_status = plan.identifiable ? :identified : :not_identified_by_procedure
        return merge(raw_res, (;
            identification_status = identification_status,
            identifiable = plan.identifiable,
            n_units = plan.n_units,
            n_transitions = plan.n_transitions,
            skipped_gaps = plan.skipped_gaps,
            dt_col = plan.dt_col,
            cluster_col = plan.cluster_col,
            source_id_col = plan.source_id_col,
        ))
    elseif plan.engine === :bayesian_cluster_hurdle
        plan.cluster_col === nothing && throw(ArgumentError(
            "run_estimation_plan for :bayesian_cluster_hurdle requires cluster_col",
        ))
        haskey(merged_kw, :prior) || throw(ArgumentError(
            "run_estimation_plan for :bayesian_cluster_hurdle requires prior::ClusterHurdlePrior",
        ))
        prior = merged_kw.prior
        extra = (; (
            k => v for (k, v) in pairs(merged_kw)
            if k !== :prior && k !== :cluster && k !== :offset
        )...)
        eff_cluster = get(merged_kw, :cluster, plan.cluster_col)
        eff_offset = get(merged_kw, :offset, plan.offset_col)
        return fit_bayesian_cluster_hurdle(
            plan.data,
            plan.outcome,
            plan.treatment,
            plan.adjustment_columns;
            cluster = eff_cluster,
            prior = prior,
            offset = eff_offset,
            extra...,
        )
    elseif plan.engine === :cluster_permutation
        plan.cluster_col === nothing && throw(ArgumentError(
            "run_estimation_plan for :cluster_permutation requires cluster_col",
        ))
        arm_hi = get(merged_kw, :arm_hi, nothing)
        arm_ref = get(merged_kw, :arm_ref, nothing)
        (arm_hi !== nothing && arm_ref !== nothing) || throw(ArgumentError(
            "run_estimation_plan for :cluster_permutation requires arm_hi and arm_ref",
        ))
        eff_cluster = get(merged_kw, :cluster, plan.cluster_col)
        extra = (; (
            k => v for (k, v) in pairs(merged_kw)
            if !(k in (:arm_hi, :arm_ref, :cluster, :covariates))
        )...)
        return cluster_permutation_contrast(
            plan.data,
            plan.treatment,
            plan.outcome;
            arm_hi = arm_hi,
            arm_ref = arm_ref,
            cluster = eff_cluster,
            covariates = plan.adjustment_columns,
            extra...,
        )
    else
        throw(ArgumentError("unsupported transition engine :$(plan.engine)"))
    end
end
