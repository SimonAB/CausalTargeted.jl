"""
    _estimation_plan_runner_opts(df, est_plan) -> NamedTuple

Merge [`recommend_run_options`](@ref) with planner `family_outcome` when set.
"""
function _estimation_plan_runner_opts(df::DataFrame, est_plan::EstimationPlan)
    outcome_col = est_plan.outcome
    outcome_vec = outcome_col in propertynames(df) ? df[!, outcome_col] : nothing
    opts = if outcome_vec !== nothing
        recommend_run_options(nrow(df); engine = est_plan.engine, outcome = outcome_vec)
    else
        recommend_run_options(nrow(df); engine = est_plan.engine)
    end
    if est_plan.family_outcome !== nothing
        fam = est_plan.family_outcome
        if fam in COUNT_OUTCOME_FAMILIES
            learners = recommend_count_learners(nrow(df); family = fam)
            opts = merge(opts, (;
                family_outcome = fam,
                learners = learners,
                learners_outcome = learners,
            ))
        else
            opts = merge(opts, (family_outcome = fam,))
        end
    end
    return opts
end

"""
    run_estimation_plan(df, plan; arm_hi, arm_ref, levels, policy, kwargs...) -> NamedTuple
    run_estimation_plan(plan::TransitionEstimationPlan; kwargs...)

Run the CausalTargeted engine named in `plan` using column names from
[`plan_targeted_estimation`](@ref), [`plan_session_estimation`](@ref),
[`plan_selection_estimation`](@ref), or [`plan_transition_estimation`](@ref).

For `:discrete_lmtp`, pass `arm_hi`, `arm_ref`, and `levels` to call
[`run_discrete_lmtp_contrast`](@ref), or pass `policy` for a single
[`run_discrete_lmtp`](@ref) fit.

For `:two_part_discrete_lmtp`, pass `arm_hi`, `arm_ref`, and `levels`; uses
`plan.presence_col` and `plan.intensity_col`.

When `plan` carries a recoverable `CausalDynamics.SelectionCertificate`,
`handle_missing = :ipcw` and `weight_truncation = false` are forwarded
automatically so analytic IPCW EIF variance is returned. Non-recoverable
`SelectionCertificate` plans are rejected with an `ArgumentError`.

Remaining `kwargs` are forwarded to the runner (e.g. `folds`, `rng`,
`learners_outcome`, `cluster`). When omitted, [`recommend_run_options`](@ref)
supplies defaults from `nrow(df)` and `plan.engine`.

# Identification discipline

A plan whose `identifiable` flag is `false` is **refused** by default
(`on_unidentified = :refuse`): the estimator would otherwise compute a number
that the certificate does not license as a causal contrast. Likewise, a plan
with non-empty `missing_columns` is **refused** by default
(`on_missing_adjustment = :refuse`), and a `SelectionCertificate` whose
recorded `(treatment, outcome)` disagrees with the planned query is rejected
with an `ArgumentError`. Pass `on_unidentified = :exploratory` or
`on_missing_adjustment = :exploratory` to run anyway; the returned NamedTuple
then carries `identifiable = false` and
`identification_status = :not_identified_by_procedure` (plus
`selection_recoverable = false` when certified columns are missing) so the
status travels with the estimate instead of living only in a log line.
Identified plans return `identification_status = :identified` (CausalDynamics
`IDENTIFICATION_STATUSES`).
"""
function run_estimation_plan(
    df::DataFrame,
    est_plan::EstimationPlan;
    arm_hi = nothing,
    arm_ref = nothing,
    levels = nothing,
    policy = nothing,
    folds = nothing,
    learners_outcome = nothing,
    rng = nothing,
    on_unidentified::Symbol = :refuse,
    on_missing_adjustment::Symbol = :refuse,
    kwargs...,
)
    on_unidentified in (:refuse, :exploratory) || throw(ArgumentError(
        "on_unidentified must be :refuse or :exploratory; got :$on_unidentified",
    ))
    on_missing_adjustment in (:refuse, :exploratory) || throw(ArgumentError(
        "on_missing_adjustment must be :refuse or :exploratory; got :$on_missing_adjustment",
    ))
    if !est_plan.identifiable
        if on_unidentified === :refuse
            throw(ArgumentError(
                "EstimationPlan is not graphically identifiable (strategy=" *
                "$(est_plan.strategy)); refusing to estimate. Pass " *
                "`on_unidentified = :exploratory` to compute a descriptive contrast " *
                "whose result is tagged identification_status = :not_identified_by_procedure.",
            ))
        end
        @warn("EstimationPlan not graphically identifiable; running as exploratory: $est_plan")
    end
    if est_plan.selection_certificate !== nothing
        _validate_selection_certificate(est_plan.selection_certificate, est_plan.treatment, est_plan.outcome)
    end
    if !isempty(est_plan.missing_columns)
        if on_missing_adjustment === :refuse
            throw(ArgumentError(
                "Required adjustment column(s) missing from panel: $(est_plan.missing_columns); " *
                "refusing to estimate. Pass `on_missing_adjustment = :exploratory` to run with " *
                "missing covariates dropped (tagged identification_status = :not_identified_by_procedure).",
            ))
        end
        @warn("Adjustment columns missing from panel; running as exploratory: $(est_plan.missing_columns)")
    end
    effective_identifiable = est_plan.identifiable && isempty(est_plan.missing_columns)
    identification_status = effective_identifiable ? :identified : :not_identified_by_procedure
    selection_missing = est_plan.selection_certificate !== nothing &&
        any(c -> c in est_plan.missing_columns, est_plan.selection_certificate.adjustment_set)
    selection_tags = est_plan.selection_certificate === nothing ? NamedTuple() : (;
        selection_recoverable = est_plan.selection_certificate.recoverable && !selection_missing,
        selection_status = selection_missing ? :missing_adjustment_columns : est_plan.selection_certificate.status,
        handle_missing = est_plan.handle_missing,
    )
    tag = result -> merge(result, (;
        identification_status = identification_status,
        identifiable = effective_identifiable,
    ), selection_tags)
    if est_plan.estimability === :underpowered
        @warn("Empirical support below threshold: min_complete_n=$(est_plan.min_complete_n)")
    elseif est_plan.estimability === :structural_skip
        throw(ArgumentError(
            "EstimationPlan structural_skip: $(est_plan.missingness_note)",
        ))
    elseif est_plan.estimability === :empty
        throw(ArgumentError(
            "EstimationPlan has no complete cases across analysis columns " *
            "(min_complete_n=$(something(est_plan.min_complete_n, 0)))",
        ))
    end

    opts = _estimation_plan_runner_opts(df, est_plan)
    folds = something(folds, opts.folds)
    learners_outcome = something(learners_outcome, opts.learners_outcome)
    rng = something(rng, StableRNG(1))
    family_kw = if hasproperty(opts, :family_outcome)
        (family_outcome = opts.family_outcome,)
    else
        NamedTuple()
    end
    missing_kw = est_plan.handle_missing === :drop ? NamedTuple() :
        (handle_missing = est_plan.handle_missing,)
    trunc_kw = est_plan.weight_truncation === nothing ? NamedTuple() :
        (weight_truncation = est_plan.weight_truncation,)
    shared = (;
        baseline = est_plan.baseline,
        folds,
        learners_outcome,
        rng,
    )
    discrete_shared = merge(shared, family_kw, missing_kw, trunc_kw)
    two_part_shared = merge(shared, missing_kw, trunc_kw)

    if est_plan.engine === :discrete_lmtp
        if arm_hi !== nothing && arm_ref !== nothing
            levels === nothing && throw(ArgumentError(
                "run_estimation_plan for :discrete_lmtp contrast requires levels",
            ))
            return tag(run_discrete_lmtp_contrast(
                df, est_plan.treatment, est_plan.outcome;
                arm_hi = arm_hi,
                arm_ref = arm_ref,
                levels = levels,
                discrete_shared...,
                kwargs...,
            ))
        elseif policy !== nothing
            return tag(run_discrete_lmtp(
                df, est_plan.treatment, est_plan.outcome;
                policy = policy,
                discrete_shared...,
                kwargs...,
            ))
        else
            throw(ArgumentError(
                "run_estimation_plan for :discrete_lmtp requires arm_hi/arm_ref/levels " *
                "or policy",
            ))
        end
    elseif est_plan.engine === :two_part_discrete_lmtp
        est_plan.presence_col === nothing && throw(ArgumentError(
            "two-part plan missing presence_col; set OutcomeKind.hurdle in outcome_specs",
        ))
        est_plan.intensity_col === nothing && throw(ArgumentError(
            "two-part plan missing intensity_col; set OutcomeKind.hurdle in outcome_specs",
        ))
        arm_hi === nothing && throw(ArgumentError(
            "run_estimation_plan for :two_part_discrete_lmtp requires arm_hi, arm_ref, levels",
        ))
        arm_ref === nothing && throw(ArgumentError(
            "run_estimation_plan for :two_part_discrete_lmtp requires arm_hi, arm_ref, levels",
        ))
        levels === nothing && throw(ArgumentError(
            "run_estimation_plan for :two_part_discrete_lmtp requires arm_hi, arm_ref, levels",
        ))
        return tag(run_two_part_discrete_lmtp_contrast(
            df, est_plan.treatment;
            presence = est_plan.presence_col,
            intensity = est_plan.intensity_col,
            arm_hi = arm_hi,
            arm_ref = arm_ref,
            levels = levels,
            two_part_shared...,
            family_presence = :binomial,
            family_intensity = :gaussian,
            kwargs...,
        ))
    elseif est_plan.engine === :sequential_lmtp
        throw(ArgumentError(
            "run_estimation_plan does not run :sequential_lmtp; use " *
            "sequential_spec_from_identification + run_sequential_lmtp",
        ))
    elseif est_plan.engine === :lmtp_grid
        throw(ArgumentError(
            "run_estimation_plan does not run :lmtp_grid; use run_lmtp_grid with " *
            "est_plan.treatment, est_plan.outcome, and est_plan.baseline",
        ))
    else
        throw(ArgumentError("unsupported EstimationPlan engine=$(est_plan.engine)"))
    end
end
