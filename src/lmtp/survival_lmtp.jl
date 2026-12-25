"""Discrete-time event-time, survival, and competing-risks LMTP.

Estimates event-free survival ``E[S_{\\mathrm{horizon}}^d]`` or cause-specific
cumulative incidence ``\\Pr(T \\le \\mathrm{horizon}, J = 1)`` under an MTP or
discrete policy ``d`` applied to time-ordered treatments, with time-varying
cross-fitted censoring hazards and the sequential survival EIF.

Wide data layout (one row per unit):

- treatments `A1,…,AT` (continuous or categorical when discrete `policies` are given)
- event-free indicators `S1,…,ST` (`St = 1` if still event-free after occasion `t`;
  once 0, stays 0) for [`SurvivalPolicy`](@ref), or primary/competing event
  indicators (`events`, `competing_events`) for [`CompetingRiskSurvivalPolicy`](@ref)
- optional time-varying covariates before each `A_t`
- optional right-censoring indicators `C1,…,CT` (`Ct = 1` if censored at `t`),
  kept strictly distinct from competing events

# References

- Díaz, I., Hoffman, K. L., & Hejazi, N. S. (2024). Causal survival analysis under
  competing risks using longitudinal modified treatment policies. *Lifetime Data Analysis*,
  30, 213–236. doi:10.1007/s10985-023-09606-7
- Díaz, I., Williams, N., Hoffman, K. L., & Schenck, E. J. (2023). Nonparametric
  causal effects based on longitudinal modified treatment policies. *JASA*,
  118(542), 846–857.
"""

function _resolve_survival_censor(censor::Vector{Symbol}, censoring::Vector{Symbol})
    if !isempty(censor) && !isempty(censoring)
        censor == censoring || throw(ArgumentError(
            "censor and censoring cannot specify different columns",
        ))
        return censor
    end
    return isempty(censoring) ? censor : censoring
end

function _normalise_survival_discrete_policies(policies, T::Int; allow_empty::Bool = false)
    pols = if policies isa DiscreteTreatmentPolicy
        DiscreteTreatmentPolicy[policies]
    else
        DiscreteTreatmentPolicy[p for p in policies]
    end
    if isempty(pols)
        allow_empty || throw(ArgumentError("discrete survival path requires at least one DiscreteTreatmentPolicy"))
        return DiscreteTreatmentPolicy[]
    end
    if length(pols) == 1
        return DiscreteTreatmentPolicy[pols[1] for _ in 1:T]
    end
    length(pols) == T || throw(ArgumentError(
        "policies length ($(length(pols))) must be 1 (broadcast to all times) or $T",
    ))
    return pols
end

function _resolve_survival_policies(
    shift::AbstractMTPPolicy,
    policies,
    T::Int,
)
    if shift isa DiscreteTreatmentPolicy
        pol_input = policies isa DiscreteTreatmentPolicy ? DiscreteTreatmentPolicy[policies] :
            collect(DiscreteTreatmentPolicy, policies)
        isempty(pol_input) || throw(ArgumentError(
            "supply either shift::DiscreteTreatmentPolicy or policies, not both",
        ))
        return shift_policy_from_settings(), _normalise_survival_discrete_policies(shift, T)
    end
    shift isa AbstractContinuousPolicy || throw(ArgumentError(
        "unsupported policy type $(typeof(shift)) for survival LMTP",
    ))
    pols = _normalise_survival_discrete_policies(policies, T; allow_empty = true)
    return shift, pols
end

"""
    SurvivalPolicy(treatments, surv, baseline; time_vary, censor, censoring, shift, horizon, policies)

Discrete-time survival estimand: ``E[S_{\\mathrm{horizon}}^{d}]`` under an MTP
`d` (continuous `shift` or discrete `policies`) applied to every treatment time.
`surv[t]` is the event-free indicator at occasion `t`.
"""
struct SurvivalPolicy <: Estimand
    treatments::Vector{Symbol}
    surv::Vector{Symbol}
    baseline::Vector{Symbol}
    time_vary::Vector{Vector{Symbol}}
    censor::Vector{Symbol}
    shift::AbstractContinuousPolicy
    horizon::Int
    policies::Vector{DiscreteTreatmentPolicy}
end

function SurvivalPolicy(
    treatments::Vector{Symbol},
    surv::Vector{Symbol},
    baseline::Vector{Symbol},
    time_vary::Vector{Vector{Symbol}},
    censor::Vector{Symbol},
    shift::AbstractContinuousPolicy,
    horizon::Int,
)
    return SurvivalPolicy(
        treatments, surv, baseline, time_vary, censor, shift, horizon,
        DiscreteTreatmentPolicy[],
    )
end

function SurvivalPolicy(
    treatments::Vector{Symbol},
    surv::Vector{Symbol},
    baseline::Vector{Symbol};
    time_vary::Vector{Vector{Symbol}} = [Symbol[] for _ in treatments],
    censor::Vector{Symbol} = Symbol[],
    censoring::Vector{Symbol} = Symbol[],
    shift::AbstractMTPPolicy = shift_policy_from_settings(),
    horizon::Union{Nothing, Int} = nothing,
    policies = DiscreteTreatmentPolicy[],
)
    T = length(treatments)
    T >= 1 || throw(ArgumentError("need at least one treatment time"))
    length(surv) == T || throw(ArgumentError(
        "surv length ($(length(surv))) must match treatments ($T)",
    ))
    length(time_vary) == T || throw(ArgumentError(
        "time_vary length must equal treatments",
    ))
    resolved_censor = _resolve_survival_censor(censor, censoring)
    isempty(resolved_censor) || length(resolved_censor) == T || throw(ArgumentError(
        "censor length must be 0 or equal treatments ($T)",
    ))
    h = horizon === nothing ? T : Int(horizon)
    (1 <= h <= T) || throw(ArgumentError("horizon must be in 1:$T, got $h"))
    cont_shift, pols = _resolve_survival_policies(shift, policies, T)
    return SurvivalPolicy(
        treatments, surv, baseline, time_vary, resolved_censor, cont_shift, h, pols,
    )
end

estimand_engine(::SurvivalPolicy) = :survival_lmtp

"""
    CompetingRiskSurvivalPolicy(treatments, events, competing_events, baseline; time_vary, censor, censoring, shift, horizon, policies)

Discrete-time competing-risks cumulative incidence estimand:
``\\Pr(T^d \\le \\mathrm{horizon}, J^d = 1)`` under an MTP `d`, where `events[t]`
records the primary event (absorbs at 1), `competing_events[t]` records the
competing event (absorbs at 0), and optional `censor`/`censoring` records
right-censoring (kept strictly distinct from competing events).
"""
struct CompetingRiskSurvivalPolicy <: Estimand
    treatments::Vector{Symbol}
    events::Vector{Symbol}
    competing_events::Vector{Symbol}
    baseline::Vector{Symbol}
    time_vary::Vector{Vector{Symbol}}
    censor::Vector{Symbol}
    shift::AbstractContinuousPolicy
    horizon::Int
    policies::Vector{DiscreteTreatmentPolicy}
end

function CompetingRiskSurvivalPolicy(
    treatments::Vector{Symbol},
    events::Vector{Symbol},
    competing_events::Vector{Symbol},
    baseline::Vector{Symbol};
    time_vary::Vector{Vector{Symbol}} = [Symbol[] for _ in treatments],
    censor::Vector{Symbol} = Symbol[],
    censoring::Vector{Symbol} = Symbol[],
    shift::AbstractMTPPolicy = shift_policy_from_settings(),
    horizon::Union{Nothing, Int} = nothing,
    policies = DiscreteTreatmentPolicy[],
)
    T = length(treatments)
    T >= 1 || throw(ArgumentError("need at least one treatment time"))
    length(events) == T || throw(ArgumentError(
        "events length ($(length(events))) must match treatments ($T)",
    ))
    length(competing_events) == T || throw(ArgumentError(
        "competing_events length ($(length(competing_events))) must match treatments ($T)",
    ))
    length(time_vary) == T || throw(ArgumentError(
        "time_vary length must equal treatments",
    ))
    resolved_censor = _resolve_survival_censor(censor, censoring)
    isempty(resolved_censor) || length(resolved_censor) == T || throw(ArgumentError(
        "censor length must be 0 or equal treatments ($T)",
    ))
    isempty(intersect(Set(events), Set(competing_events))) || throw(ArgumentError(
        "events and competing_events columns must be distinct",
    ))
    if !isempty(resolved_censor)
        isempty(intersect(Set(competing_events), Set(resolved_censor))) || throw(ArgumentError(
            "competing_events and right-censoring columns must be strictly distinct",
        ))
        isempty(intersect(Set(events), Set(resolved_censor))) || throw(ArgumentError(
            "events and right-censoring columns must be strictly distinct",
        ))
    end
    h = horizon === nothing ? T : Int(horizon)
    (1 <= h <= T) || throw(ArgumentError("horizon must be in 1:$T, got $h"))
    cont_shift, pols = _resolve_survival_policies(shift, policies, T)
    return CompetingRiskSurvivalPolicy(
        treatments, events, competing_events, baseline, time_vary, resolved_censor,
        cont_shift, h, pols,
    )
end

function CompetingRiskSurvivalPolicy(;
    treatments::Vector{Symbol},
    events::Vector{Symbol},
    competing_events::Vector{Symbol},
    baseline::Vector{Symbol} = Symbol[],
    time_vary::Vector{Vector{Symbol}} = [Symbol[] for _ in treatments],
    censor::Vector{Symbol} = Symbol[],
    censoring::Vector{Symbol} = Symbol[],
    shift::AbstractMTPPolicy = shift_policy_from_settings(),
    horizon::Union{Nothing, Int} = nothing,
    policies = DiscreteTreatmentPolicy[],
)
    return CompetingRiskSurvivalPolicy(
        treatments, events, competing_events, baseline;
        time_vary = time_vary,
        censor = censor,
        censoring = censoring,
        shift = shift,
        horizon = horizon,
        policies = policies,
    )
end

estimand_engine(::CompetingRiskSurvivalPolicy) = :survival_lmtp

"""
    _censor_ipcw(data, censor, baseline, horizon; learners, rng) -> Vector{Float64}

Baseline inverse-probability-of-remaining-uncensored weights through `horizon`.
Retained for backwards compatibility; [`run_survival_lmtp`](@ref) uses
time-varying cross-fitted censoring hazards.
"""
function _censor_ipcw(
    data::DataFrame,
    censor::Vector{Symbol},
    baseline::Vector{Symbol},
    horizon::Int;
    learners = DEFAULT_SL_LEARNERS,
    rng::AbstractRNG = StableRNG(0),
)
    n = nrow(data)
    isempty(censor) && return ones(n)
    cens = falses(n)
    for t in 1:horizon
        cens .|= (Float64.(data[!, censor[t]]) .> 0.5)
    end
    all(.!cens) && return ones(n)
    y_unc = Float64.(.!cens)
    X = design_matrix(data, baseline)
    sl = fit_super_learner(X, y_unc; learners = learners, family = :binomial, metalearner = :invmse, rng = rng)
    p = clamp.(predict_super_learner(sl, X), 0.05, 1.0)
    return ifelse.(cens, 0.0, 1.0 ./ p)
end

"""
    _uncensored_indicators(data, censor, h) -> Vector{BitVector}

Cumulative uncensored indicators ``\\bar{C}_{t,i} = 0`` for `t in 1:h`.
Accepts both monotone (`C_t = 1` for all later `t`) and incident (`C_t = 1` at
the censoring occasion only) indicators.
"""
function _uncensored_indicators(data::DataFrame, censor::Vector{Symbol}, h::Int)
    n = nrow(data)
    isempty(censor) && return [trues(n) for _ in 1:h]
    uncensored_by = Vector{BitVector}(undef, h)
    prev = trues(n)
    for t in 1:h
        col = data[!, censor[t]]
        cens_t = falses(n)
        @inbounds for i in 1:n
            prev[i] || continue
            v = col[i]
            ismissing(v) && throw(ArgumentError(
                "censoring column :$(censor[t]) contains missing value for uncensored row $i",
            ))
            cens_t[i] = Float64(v) > 0.5
        end
        curr = prev .& .!cens_t
        uncensored_by[t] = curr
        prev = curr
    end
    return uncensored_by
end

function _build_survival_risk_profile(
    data::DataFrame,
    surv::Vector{Symbol},
    uncensored_by::Vector{BitVector},
    h::Int,
)
    n = nrow(data)
    event_at_risk = Vector{BitVector}(undef, h)
    at_risk_enter = Vector{BitVector}(undef, h)
    absorbed_primary = [falses(n) for _ in 1:h]
    for t in 1:h
        if t == 1
            event_at_risk[1] = trues(n)
            at_risk_enter[1] = trues(n)
        else
            event_at_risk[t] = Float64.(data[!, surv[t - 1]]) .> 0.5
            at_risk_enter[t] = event_at_risk[t] .& uncensored_by[t - 1]
        end
    end
    terminal_y = Float64.(data[!, surv[h]])
    return (
        event_at_risk = event_at_risk,
        at_risk_enter = at_risk_enter,
        absorbed_primary = absorbed_primary,
        terminal_y = terminal_y,
    )
end

function _build_competing_risk_profile(
    data::DataFrame,
    events::Vector{Symbol},
    competing_events::Vector{Symbol},
    uncensored_by::Vector{BitVector},
    h::Int,
)
    n = nrow(data)
    primary_by = Vector{BitVector}(undef, h)
    competing_by = Vector{BitVector}(undef, h)
    p_acc = falses(n)
    c_acc = falses(n)
    for t in 1:h
        e1 = Float64.(data[!, events[t]]) .> 0.5
        e2 = Float64.(data[!, competing_events[t]]) .> 0.5
        both = (.!p_acc) .& (.!c_acc) .& uncensored_by[t] .& e1 .& e2
        any(both) && throw(ArgumentError(
            "unit(s) experienced both primary and competing event simultaneously at occasion $t",
        ))
        still_free = (.!p_acc) .& (.!c_acc)
        p_acc = p_acc .| (still_free .& e1)
        c_acc = c_acc .| (still_free .& e2)
        primary_by[t] = copy(p_acc)
        competing_by[t] = copy(c_acc)
    end

    event_at_risk = Vector{BitVector}(undef, h)
    at_risk_enter = Vector{BitVector}(undef, h)
    absorbed_primary = Vector{BitVector}(undef, h)
    for t in 1:h
        if t == 1
            event_at_risk[1] = trues(n)
            at_risk_enter[1] = trues(n)
            absorbed_primary[1] = falses(n)
        else
            event_at_risk[t] = (.!primary_by[t - 1]) .& (.!competing_by[t - 1])
            at_risk_enter[t] = event_at_risk[t] .& uncensored_by[t - 1]
            absorbed_primary[t] = primary_by[t - 1]
        end
    end
    terminal_y = Float64.(primary_by[h])
    return (
        event_at_risk = event_at_risk,
        at_risk_enter = at_risk_enter,
        absorbed_primary = absorbed_primary,
        terminal_y = terminal_y,
    )
end

function _survival_censor_prob_step(
    df::DataFrame,
    censor_schema::CovariateSchema,
    train_enter::Vector{Int},
    test_enter::Vector{Int},
    uncensored_target::BitVector;
    learners,
    rng::AbstractRNG,
    p_floor::Float64,
)
    isempty(test_enter) && return Float64[]
    isempty(train_enter) && return ones(length(test_enter))
    y_unc = Float64.(uncensored_target[train_enter])
    all(==(1.0), y_unc) && return ones(length(test_enter))
    all(==(0.0), y_unc) && return fill(p_floor, length(test_enter))
    X_tr = design_matrix(censor_schema, df[train_enter, :])
    X_te = design_matrix(censor_schema, df[test_enter, :])
    sl_c = fit_super_learner(
        X_tr, y_unc;
        learners = learners, family = :binomial, metalearner = :invmse, rng = rng,
    )
    return clamp.(predict_super_learner(sl_c, X_te), p_floor, 1.0)
end

function _continuous_survival_density_ratio_step(
    data_clean::DataFrame,
    trt::Symbol,
    policy_schema::CovariateSchema,
    shift::AbstractContinuousPolicy,
    a_raw::Vector{Float64},
    a_nat::Vector{Float64},
    a_pol::Vector{Float64},
    delta::Float64,
    train_enter::Vector{Int},
    test_enter::Vector{Int};
    learners,
    rng::AbstractRNG,
    weight_truncation::Bool,
    trunc::Float64,
)
    isempty(test_enter) && return Float64[]
    if isempty(train_enter) || all(isequal.(a_pol, a_nat))
        return ones(length(test_enter))
    end
    density_tr = let vals = _policy_density_values(shift, a_raw[train_enter])
        vals === nothing ? a_raw[train_enter] : vals
    end
    density_te = let vals = _policy_density_values(shift, a_raw[test_enter])
        vals === nothing ? a_raw[test_enter] : vals
    end
    X_tr = design_matrix(policy_schema, data_clean[train_enter, :])
    X_te = design_matrix(policy_schema, data_clean[test_enter, :])
    sl_a = fit_super_learner(X_tr, density_tr; learners = learners, rng = rng)
    μ_tr = predict_super_learner(sl_a, X_tr)
    μ_te = predict_super_learner(sl_a, X_te)
    σ_a = robust_residual_sd(density_tr .- μ_tr)

    H = if shift isa SmoothBoundedLogitShiftPolicy
        z1 = density_te .+ delta
        ratio_fn = weight_truncation ? _mtp_clever_covariate_gaussian :
            _mtp_clever_covariate_gaussian_uncapped
        ratio_fn(density_te, z1, μ_te, σ_a)
    elseif shift isa FeasibleAdditiveShiftPolicy
        step = _feasible_step(shift, delta)
        _feasible_gaussian_ratio(
            a_raw[test_enter], μ_te, σ_a, shift, step, nothing;
            weight_truncation = weight_truncation,
        )
    elseif shift isa ProportionalHeadroomPolicy
        _headroom_gaussian_ratio(
            a_raw[test_enter], μ_te, σ_a, shift, delta, nothing;
            weight_truncation = weight_truncation,
        )
    else
        L, U = exposure_bounds(a_raw, shift.lower_q, shift.upper_q)
        req = if shift.scale in ("z", "raw", "global_sd", "stratum_sd")
            requested_shift(delta, a_raw, trues(length(a_raw)), shift.scale)
        else
            mean(a_pol[test_enter] .- a_nat[test_enter])
        end
        _mtp_clever_covariate_clamp_aware(a_raw[test_enter], μ_te, σ_a, req, L, U)
    end
    if weight_truncation
        H = truncate_weights(H; trunc = trunc)
    end
    return H
end

function _survival_inference_status(
    is_discrete::Bool,
    cont_shift::AbstractContinuousPolicy,
    positivity,
    weight_truncation::Bool,
    imputed_covariates::Bool,
)
    imputed_covariates && return :unsupported_covariate_imputation
    if is_discrete
        positivity !== nothing && !positivity.ok && return :positivity_violation
        weight_truncation && return :truncated_weights
        return :available
    end
    cont_shift isa ShiftPolicy && return :unsupported_continuous_policy
    weight_truncation && return :truncated_weights
    return :available
end

function _run_survival_lmtp_core(
    data::DataFrame,
    treatments::Vector{Symbol},
    outcome_cols::Vector{Symbol},
    competing_cols::Vector{Symbol},
    baseline::Vector{Symbol},
    time_vary::Vector{Vector{Symbol}},
    resolved_censor::Vector{Symbol},
    cont_shift::AbstractContinuousPolicy,
    pols::Vector{DiscreteTreatmentPolicy};
    is_competing_risk::Bool,
    delta::Float64,
    horizon::Int,
    folds::Int,
    learners,
    learners_trt,
    rng::AbstractRNG,
    handle_missing::Symbol,
    trunc::Float64,
    weight_truncation::Bool,
    cluster::Union{Nothing, Symbol, AbstractVector} = nothing,
    fold_groups::Union{Nothing, AbstractVector} = nothing,
)
    validate_contrast_learners(learners; context = "run_survival_lmtp")
    T = length(treatments)
    h = horizon
    trunc >= 1 || throw(ArgumentError("survival LMTP weight truncation must be ≥ 1"))
    fold_groups === nothing || length(fold_groups) == nrow(data) || throw(ArgumentError(
        "fold_groups must align with the original input rows",
    ))
    if cluster isa Symbol
        hasproperty(data, cluster) || throw(ArgumentError(
            "cluster column :$cluster not found in data",
        ))
    elseif cluster isa AbstractVector
        length(cluster) == nrow(data) || throw(ArgumentError(
            "cluster length ($(length(cluster))) must match nrow(data) ($(nrow(data)))",
        ))
    end

    missing_covars = unique(vcat(
        baseline,
        reduce(vcat, time_vary[1:h]; init = Symbol[]),
        treatments[1:h],
        h > 1 ? outcome_cols[1:(h - 1)] : Symbol[],
        is_competing_risk ? competing_cols[1:h] : Symbol[],
    ))
    needs_row_idx = cluster !== nothing || fold_groups !== nothing
    row_index_col = Symbol("_ct_input_row")
    if needs_row_idx
        while row_index_col in propertynames(data)
            row_index_col = Symbol(string(row_index_col), "_")
        end
        input_df = copy(data)
        input_df[!, row_index_col] = collect(1:nrow(data))
    else
        input_df = data
    end
    miss = handle_missing_data(
        input_df, outcome_cols[h], missing_covars, handle_missing;
        rng = rng, rung = :L2, time_indexed = true,
    )
    data_clean, ipcw_w, extra_cols = miss
    input_rows = needs_row_idx ? collect(Int, data_clean[!, row_index_col]) : nothing
    needs_row_idx && select!(data_clean, Not(row_index_col))
    analysis_fold_groups = fold_groups === nothing ? nothing : collect(fold_groups[input_rows])
    baseline_eff = unique(vcat(baseline, extra_cols))
    n = nrow(data_clean)
    cluster_ids = resolve_cluster_ids(
        data_clean, cluster, n; input_n = nrow(data), input_rows = input_rows,
    )
    if cluster_ids !== nothing && any(ismissing, cluster_ids)
        throw(ArgumentError("cluster contains missing values"))
    end
    for t in 1:h
        hasproperty(data_clean, treatments[t]) || throw(ArgumentError("missing $(treatments[t])"))
        hasproperty(data_clean, outcome_cols[t]) || throw(ArgumentError("missing $(outcome_cols[t])"))
        if is_competing_risk
            hasproperty(data_clean, competing_cols[t]) || throw(ArgumentError("missing $(competing_cols[t])"))
        end
        if !isempty(resolved_censor)
            hasproperty(data_clean, resolved_censor[t]) || throw(ArgumentError("missing $(resolved_censor[t])"))
        end
    end

    is_discrete = !isempty(pols)
    req_folds = max(2, folds)
    insufficient_clusters = (cluster_ids !== nothing && length(unique(cluster_ids)) < 2) ||
        (analysis_fold_groups !== nothing && length(unique(analysis_fold_groups)) < 2)
    if n < 2 || n < req_folds || insufficient_clusters
        cluster_meta = _sequential_cluster_meta(cluster_ids)
        return with_missingness(merge((
            estimate = NaN,
            se = NaN,
            ci_lower = NaN,
            ci_upper = NaN,
            ic = fill(NaN, n),
            inference_status = :insufficient_sample,
            out_of_range_estimate = false,
            interval_scale = :unavailable,
            n = n,
            times = h,
            horizon = h,
            delta = is_discrete ? NaN : delta,
            estimand = is_competing_risk ? :competing_risk_survival : :survival,
            density_ratio = is_discrete ? :classification : :gaussian,
            positivity = nothing,
            n_changed = 0,
        ), cluster_meta), miss.meta)
    end

    if any(ipcw_w .> 0)
        pos = ipcw_w .> 0
        ipcw_w = copy(ipcw_w)
        ipcw_w[pos] ./= mean(ipcw_w[pos])
    end

    uncensored_by = _uncensored_indicators(data_clean, resolved_censor, h)
    profile = is_competing_risk ?
        _build_competing_risk_profile(data_clean, outcome_cols, competing_cols, uncensored_by, h) :
        _build_survival_risk_profile(data_clean, outcome_cols, uncensored_by, h)

    trts_h = treatments[1:h]

    analysis = data_clean
    schema_df = data_clean
    a_raw = Vector{Vector{Float64}}(undef, h)
    a_nat_cont = Vector{Vector{Float64}}(undef, h)
    a_pol_cont = Vector{Vector{Float64}}(undef, h)
    a_nat_disc = Vector{Vector}(undef, h)
    a_pol_disc = Vector{Vector}(undef, h)
    treatment_levels = Vector{Vector}(undef, h)
    policy_design = Vector{Matrix{Float64}}(undef, h)
    W0 = zeros(n, 0)

    policy_histories = [
        unique(vcat(
            baseline_eff,
            reduce(vcat, time_vary[1:t]; init = Symbol[]),
            treatments[1:(t - 1)],
        )) for t in 1:h
    ]
    censor_histories = [
        unique(vcat(
            baseline_eff,
            reduce(vcat, time_vary[1:t]; init = Symbol[]),
            treatments[1:t],
        )) for t in 1:h
    ]

    if is_discrete
        pols_h = pols[1:h]
        _validate_sequential_treatment_kinds(data_clean, trts_h, pols_h)
        analysis = copy(data_clean)
        for trt in trts_h
            analysis[!, trt] = _factorise_treatment(analysis[!, trt])
        end
        baseline_schema = fit_covariate_schema(analysis, baseline_eff)
        W0 = isempty(baseline_eff) ? zeros(n, 0) :
            Matrix{Float64}(_covariate_matrix(baseline_schema, analysis))
        for t in 1:h
            a_nat_disc[t] = collect(analysis[!, trts_h[t]])
            a_pol_disc[t] = _factorise_treatment(
                apply_discrete_policy(a_nat_disc[t], W0, pols_h[t]),
            )
            treatment_levels[t] = _canonical_treatment_levels(a_nat_disc[t], pols_h[t])
        end
        schema_df = _pad_sequential_factor_levels(analysis, trts_h, a_pol_disc)
        for t in 1:h
            ph_schema = fit_covariate_schema(schema_df, policy_histories[t])
            policy_design[t] = isempty(policy_histories[t]) ? zeros(n, 0) :
                Matrix{Float64}(_covariate_matrix(ph_schema, analysis))
        end
    else
        for t in 1:h
            a = Float64.(data_clean[!, trts_h[t]])
            a_raw[t] = a
            a_nat_cont[t] = apply_policy_values(a, 0.0, cont_shift)
            a_pol_cont[t] = apply_policy_values(a, delta, cont_shift)
        end
    end

    outcome_schemas = is_discrete ?
        [fit_covariate_schema(schema_df, history) for history in censor_histories] : CovariateSchema[]
    policy_schemas = [fit_covariate_schema(schema_df, policy_histories[t]) for t in 1:h]
    censor_schemas = if isempty(resolved_censor)
        CovariateSchema[]
    elseif is_discrete
        outcome_schemas
    else
        [fit_covariate_schema(schema_df, history) for history in censor_histories]
    end

    fold_sets = _discrete_lmtp_fold_sets(
        n, folds, rng;
        cluster_ids = cluster_ids, fold_groups = analysis_fold_groups,
    )
    Q_policy = [zeros(n) for _ in 1:h]
    Q_observed = [zeros(n) for _ in 1:h]
    r_trt = [ones(n) for _ in 1:h]
    p_uncensor = [ones(n) for _ in 1:h]
    cens_floor = weight_truncation ? 0.05 : 1e-4

    for test_idx in fold_sets
        train_idx = _complement_indices(n, test_idx)
        qnext_train = copy(profile.terminal_y[train_idx])

        for t in h:-1:1
            train_fit_local = findall(
                i -> profile.at_risk_enter[t][i] && uncensored_by[t][i],
                train_idx,
            )
            train_fit_rows = train_idx[train_fit_local]
            train_enter_local = findall(i -> profile.at_risk_enter[t][i], train_idx)
            train_enter_rows = train_idx[train_enter_local]
            test_enter_rows = test_idx[profile.at_risk_enter[t][test_idx]]
            test_primary_rows = test_idx[profile.absorbed_primary[t][test_idx]]

            if !isempty(test_primary_rows)
                Q_observed[t][test_primary_rows] .= 1.0
                Q_policy[t][test_primary_rows] .= 1.0
            end

            if !isempty(train_fit_rows)
                if is_discrete
                    sl_Q = _fit_sl_outcome(
                        analysis[train_fit_rows, :], censor_histories[t],
                        qnext_train[train_fit_local];
                        treatment = nothing, learners = learners, rng = rng,
                        schema = outcome_schemas[t],
                    )
                    if !isempty(test_enter_rows)
                        block = analysis[test_enter_rows, :]
                        Q_observed[t][test_enter_rows] .= clamp.(
                            _predict_sl(sl_Q, block, censor_histories[t]; treatment = nothing),
                            0.0, 1.0,
                        )
                        cf_te = _counterfactual_frame(block, trts_h[t], a_pol_disc[t][test_enter_rows])
                        Q_policy[t][test_enter_rows] .= clamp.(
                            _predict_sl(sl_Q, cf_te, censor_histories[t]; treatment = nothing),
                            0.0, 1.0,
                        )
                    end
                    if t > 1
                        qnext_next = zeros(length(train_idx))
                        prim_tr = findall(i -> profile.absorbed_primary[t][i], train_idx)
                        !isempty(prim_tr) && (qnext_next[prim_tr] .= 1.0)
                        if !isempty(train_enter_rows)
                            cf_tr = _counterfactual_frame(
                                analysis[train_enter_rows, :], trts_h[t], a_pol_disc[t][train_enter_rows],
                            )
                            qnext_next[train_enter_local] .= clamp.(
                                _predict_sl(sl_Q, cf_tr, censor_histories[t]; treatment = nothing),
                                0.0, 1.0,
                            )
                        end
                        qnext_train = qnext_next
                    end
                else
                    sl_Q = _fit_sl_outcome(
                        data_clean[train_fit_rows, :], policy_histories[t],
                        qnext_train[train_fit_local];
                        treatment = trts_h[t], learners = learners, rng = rng,
                        schema = policy_schemas[t],
                    )
                    if !isempty(test_enter_rows)
                        block = data_clean[test_enter_rows, :]
                        Q_observed[t][test_enter_rows] .= clamp.(
                            _predict_sl(sl_Q, block, policy_histories[t]; treatment = trts_h[t]),
                            0.0, 1.0,
                        )
                        Q_policy[t][test_enter_rows] .= clamp.(
                            _predict_sl(
                                sl_Q, block, policy_histories[t];
                                treatment = trts_h[t],
                                treatment_values = a_pol_cont[t][test_enter_rows],
                            ),
                            0.0, 1.0,
                        )
                    end
                    if t > 1
                        qnext_next = zeros(length(train_idx))
                        prim_tr = findall(i -> profile.absorbed_primary[t][i], train_idx)
                        !isempty(prim_tr) && (qnext_next[prim_tr] .= 1.0)
                        if !isempty(train_enter_rows)
                            qnext_next[train_enter_local] .= clamp.(
                                _predict_sl(
                                    sl_Q, data_clean[train_enter_rows, :], policy_histories[t];
                                    treatment = trts_h[t],
                                    treatment_values = a_pol_cont[t][train_enter_rows],
                                ),
                                0.0, 1.0,
                            )
                        end
                        qnext_train = qnext_next
                    end
                end
            else
                fallback = isempty(qnext_train) ? 0.0 : clamp(mean(qnext_train), 0.0, 1.0)
                if !isempty(test_enter_rows)
                    Q_observed[t][test_enter_rows] .= fallback
                    Q_policy[t][test_enter_rows] .= fallback
                end
                if t > 1
                    qnext_next = zeros(length(train_idx))
                    prim_tr = findall(i -> profile.absorbed_primary[t][i], train_idx)
                    !isempty(prim_tr) && (qnext_next[prim_tr] .= 1.0)
                    !isempty(train_enter_local) && (qnext_next[train_enter_local] .= fallback)
                    qnext_train = qnext_next
                end
            end

            if is_discrete && !isempty(test_enter_rows)
                pol_t = pols[t]
                if isempty(train_enter_rows) ||
                   (pol_t.mtp && all(string.(a_nat_disc[t][train_enter_rows]) .== string.(a_pol_disc[t][train_enter_rows])) &&
                    all(string.(a_nat_disc[t][test_enter_rows]) .== string.(a_pol_disc[t][test_enter_rows])))
                    r_trt[t][test_enter_rows] .= 1.0
                else
                    clf = _fit_discrete_density_ratio(
                        a_nat_disc[t][train_enter_rows],
                        a_pol_disc[t][train_enter_rows],
                        policy_design[t][train_enter_rows, :],
                        treatment_levels[t];
                        learners = learners_trt, rng = rng,
                    )
                    r_trt[t][test_enter_rows] .= _ratio_from_discrete_classifier(
                        clf,
                        a_nat_disc[t][test_enter_rows],
                        policy_design[t][test_enter_rows, :],
                        treatment_levels[t];
                        trunc = trunc,
                        mtp = pol_t.mtp,
                        a_policy = a_pol_disc[t][test_enter_rows],
                        support_mask = _discrete_policy_support(
                            a_nat_disc[t][test_enter_rows], W0[test_enter_rows, :], pol_t;
                            natural_levels = treatment_levels[t],
                        ),
                        weight_truncation = weight_truncation,
                    )
                end
            elseif !is_discrete && !isempty(test_enter_rows)
                r_trt[t][test_enter_rows] .= _continuous_survival_density_ratio_step(
                    data_clean, trts_h[t], policy_schemas[t], cont_shift,
                    a_raw[t], a_nat_cont[t], a_pol_cont[t], delta,
                    train_enter_rows, test_enter_rows;
                    learners = learners, rng = rng,
                    weight_truncation = weight_truncation, trunc = trunc,
                )
            end

            if !isempty(resolved_censor) && !isempty(test_enter_rows)
                p_uncensor[t][test_enter_rows] .= _survival_censor_prob_step(
                    is_discrete ? analysis : data_clean,
                    censor_schemas[t],
                    train_enter_rows,
                    test_enter_rows,
                    uncensored_by[t];
                    learners = learners,
                    rng = rng,
                    p_floor = cens_floor,
                )
            end
        end
    end

    score = copy(Q_policy[1])
    cum_trt_ratio = ones(n)
    cum_cens_surv = ones(n)
    @inbounds for t in 1:h
        m_next = t == h ? profile.terminal_y : Q_policy[t + 1]
        for i in eachindex(score)
            profile.at_risk_enter[t][i] && uncensored_by[t][i] || continue
            cum_trt_ratio[i] *= r_trt[t][i]
            cum_cens_surv[i] *= p_uncensor[t][i]
            cens_inv = 1.0 / max(cum_cens_surv[i], eps(Float64))
            if weight_truncation && !isempty(resolved_censor)
                cens_inv = min(cens_inv, trunc)
            end
            ratio = cum_trt_ratio[i] * cens_inv
            if weight_truncation
                ratio = min(ratio, trunc)
            end
            score[i] += ratio * (m_next[i] - Q_observed[t][i])
        end
    end

    positivity = if is_discrete
        parts = [
            discrete_positivity(
                a_nat_disc[t][profile.at_risk_enter[t]],
                a_pol_disc[t][profile.at_risk_enter[t]],
            ) for t in 1:h
        ]
        empty_support = reduce(vcat, (p.empty_support for p in parts); init = String[])
        (
            ok = all(p.ok for p in parts),
            empty_support = empty_support,
            n_observed_levels = map(p -> p.n_observed_levels, parts),
            n_policy_levels = map(p -> p.n_policy_levels, parts),
            times = parts,
        )
    else
        nothing
    end

    n_changed = is_discrete ?
        sum(t -> count(string.(a_nat_disc[t]) .!= string.(a_pol_disc[t])), 1:h) : 0

    if _uses_ipcw_weights(ipcw_w)
        s = weighted_influence_summary(score, ipcw_w)
        est = s.estimate
        ic_raw = s.ic
        se_iid = s.se
    else
        est = mean(score)
        ic_raw = score .- est
        se_iid = n > 1 ? std(ic_raw; corrected = true) / sqrt(n) : NaN
    end

    if cluster_ids !== nothing
        n_clusters = length(unique(cluster_ids))
        se_val = sqrt(max(
            cluster_robust_variance(ic_raw; cluster = cluster_ids) * n_clusters / (n_clusters - 1),
            0.0,
        ))
        ci_crit = quantile(Distributions.TDist(n_clusters - 1), 0.975)
    else
        se_val = se_iid
        ci_crit = quantile(Normal(0, 1), 0.975)
    end

    inference_status = _survival_inference_status(
        is_discrete, cont_shift, positivity, weight_truncation, !isempty(extra_cols),
    )

    out_of_range_estimate = !(0.0 < est < 1.0)
    if inference_status === :available
        if !isfinite(est) || !isfinite(se_val) || se_val < 0.0
            ci_lower, ci_upper = (NaN, NaN)
            interval_scale = :unavailable
        elseif !out_of_range_estimate && se_val > 0.0
            if cluster_ids === nothing
                ci_lower, ci_upper = _logit_wald_ci(est, se_val)
            else
                η = log(est) - log1p(-est)
                se_η = se_val / (est * (1.0 - est))
                ci_lower = _expit_stable(η - ci_crit * se_η)
                ci_upper = _expit_stable(η + ci_crit * se_η)
            end
            interval_scale = :logit
        else
            if cluster_ids === nothing
                ci_lower, ci_upper = _logit_wald_ci(est, se_val)
            else
                ci_lower = clamp(est - ci_crit * se_val, 0.0, 1.0)
                ci_upper = clamp(est + ci_crit * se_val, 0.0, 1.0)
            end
            interval_scale = :linear_clipped
            if out_of_range_estimate
                @warn "Survival LMTP one-step risk estimate ($est) is outside (0, 1); transformed logit intervals are unavailable and linear Wald bounds clipped to [0, 1] were used."
            end
        end
        ic_out = ic_raw
        se_out = se_val
    else
        ci_lower = NaN
        ci_upper = NaN
        ic_out = fill(NaN, n)
        se_out = NaN
        interval_scale = :unavailable
    end

    cluster_meta = _sequential_cluster_meta(cluster_ids)
    return with_missingness(merge((
        estimate = est,
        se = se_out,
        ci_lower = ci_lower,
        ci_upper = ci_upper,
        ic = ic_out,
        inference_status = inference_status,
        out_of_range_estimate = out_of_range_estimate,
        interval_scale = interval_scale,
        n = n,
        times = h,
        horizon = h,
        delta = is_discrete ? NaN : delta,
        estimand = is_competing_risk ? :competing_risk_survival : :survival,
        density_ratio = is_discrete ? :classification : :gaussian,
        positivity = positivity,
        n_changed = n_changed,
    ), cluster_meta), miss.meta)
end

"""
    run_survival_lmtp(data, treatments, surv; baseline, time_vary, censor, censoring, delta, horizon, ...) -> NamedTuple
    run_survival_lmtp(data, policy::SurvivalPolicy; ...) -> NamedTuple
    run_survival_lmtp(data, policy::CompetingRiskSurvivalPolicy; ...) -> NamedTuple

Cross-fitted sequential survival LMTP estimator with time-varying censoring
hazards and a one-step score based on Díaz, Hoffman & Hejazi
(2024, *Lifetime Data Analysis*, doi:10.1007/s10985-023-09606-7).

Supports continuous shifts (`ShiftPolicy` or fixed-bound policies such as
`SmoothBoundedLogitShiftPolicy`, `FeasibleAdditiveShiftPolicy`, and
`ProportionalHeadroomPolicy`), discrete treatment recode/static policies via
`policies` (or `shift::DiscreteTreatmentPolicy`), and competing-risks cumulative
incidence via [`CompetingRiskSurvivalPolicy`](@ref).

Returns finite `se`, `ci_lower`, `ci_upper`, `ic`, and
`inference_status = :available` for unclamped or discrete policies when
`weight_truncation = false` (provided positivity holds and covariates were not
imputed); truncated or quantile-clamped paths preserve point estimates and mark
interval inference unavailable (`NaN`). Because survival and cumulative-incidence
estimands lie in ``[0, 1]``, `ci_lower` and `ci_upper` use a delta-method
logit-scale Wald interval (`interval_scale = :logit`) when ``0 < \\hat\\psi < 1``
and `se > 0`, falling back to linear Wald bounds clipped to ``[0, 1]``
(`interval_scale = :linear_clipped`) when `estimate <= 0`, `estimate >= 1`, or
`se == 0`, and `:unavailable` when interval inference is withheld.
`out_of_range_estimate` records `!(0.0 < estimate < 1.0)` and triggers a warning
when an available estimate falls outside ``(0, 1)``.
"""
function run_survival_lmtp(
    data::DataFrame,
    treatments::Vector{Symbol},
    surv::Vector{Symbol};
    baseline::Vector{Symbol},
    time_vary::Vector{Vector{Symbol}} = [Symbol[] for _ in treatments],
    censor::Vector{Symbol} = Symbol[],
    censoring::Vector{Symbol} = Symbol[],
    delta::Float64 = 1.0,
    horizon::Union{Nothing, Int} = nothing,
    folds::Int = nrow(data) < 1 ? 2 : recommend_folds(nrow(data)),
    learners = recommend_learners(max(1, nrow(data))),
    learners_trt = (:logistic, :mean),
    lower_q = mtp_settings().lower_q,
    upper_q = mtp_settings().upper_q,
    shift::AbstractMTPPolicy = additive_shift_policy(; lower_q = lower_q, upper_q = upper_q),
    policies = DiscreteTreatmentPolicy[],
    rng::AbstractRNG = StableRNG(42),
    handle_missing::Symbol = :drop,
    trunc::Real = 10.0,
    weight_truncation::Bool = true,
    cluster::Union{Nothing, Symbol, AbstractVector} = nothing,
    fold_groups::Union{Nothing, AbstractVector} = nothing,
)
    T = length(treatments)
    T >= 1 || throw(ArgumentError("need at least one treatment time"))
    length(surv) == T || throw(ArgumentError("surv length must equal treatments"))
    length(time_vary) == T || throw(ArgumentError("time_vary length must equal treatments"))
    resolved_censor = _resolve_survival_censor(censor, censoring)
    isempty(resolved_censor) || length(resolved_censor) == T || throw(ArgumentError(
        "censor length must be 0 or equal treatments ($T)",
    ))
    h = horizon === nothing ? T : Int(horizon)
    (1 <= h <= T) || throw(ArgumentError("horizon must be in 1:$T"))
    cont_shift, pols = _resolve_survival_policies(shift, policies, T)

    return _run_survival_lmtp_core(
        data, treatments, surv, Symbol[], baseline, time_vary, resolved_censor,
        cont_shift, pols;
        is_competing_risk = false,
        delta = Float64(delta),
        horizon = h,
        folds = folds,
        learners = learners,
        learners_trt = learners_trt,
        rng = rng,
        handle_missing = handle_missing,
        trunc = Float64(trunc),
        weight_truncation = weight_truncation,
        cluster = cluster,
        fold_groups = fold_groups,
    )
end

function run_survival_lmtp(data::DataFrame, estimand::SurvivalPolicy; kwargs...)
    kw = (; (p.first => p.second for p in pairs(kwargs) if p.first !== :policies)...)
    policies = haskey(kwargs, :policies) ? kwargs[:policies] : estimand.policies
    return run_survival_lmtp(
        data, estimand.treatments, estimand.surv;
        baseline = estimand.baseline,
        time_vary = estimand.time_vary,
        censor = estimand.censor,
        shift = estimand.shift,
        horizon = estimand.horizon,
        policies = policies,
        kw...,
    )
end

function run_survival_lmtp(
    data::DataFrame,
    estimand::CompetingRiskSurvivalPolicy;
    delta::Float64 = 1.0,
    folds::Int = nrow(data) < 1 ? 2 : recommend_folds(nrow(data)),
    learners = recommend_learners(max(1, nrow(data))),
    learners_trt = (:logistic, :mean),
    rng::AbstractRNG = StableRNG(42),
    handle_missing::Symbol = :drop,
    trunc::Real = 10.0,
    weight_truncation::Bool = true,
    policies = estimand.policies,
    cluster::Union{Nothing, Symbol, AbstractVector} = nothing,
    fold_groups::Union{Nothing, AbstractVector} = nothing,
)
    T = length(estimand.treatments)
    pols = _normalise_survival_discrete_policies(policies, T; allow_empty = true)
    return _run_survival_lmtp_core(
        data,
        estimand.treatments,
        estimand.events,
        estimand.competing_events,
        estimand.baseline,
        estimand.time_vary,
        estimand.censor,
        estimand.shift,
        pols;
        is_competing_risk = true,
        delta = Float64(delta),
        horizon = estimand.horizon,
        folds = folds,
        learners = learners,
        learners_trt = learners_trt,
        rng = rng,
        handle_missing = handle_missing,
        trunc = Float64(trunc),
        weight_truncation = weight_truncation,
        cluster = cluster,
        fold_groups = fold_groups,
    )
end

"""
    survival_identification_certificate(unrolling, query; nuisance_source) -> IdentificationCertificate

Wrap temporal backdoor ID for a survival / event-time horizon query
(`TemporalEffectQuery` with `t_outcome = horizon`). Application code supplies
column names via [`SurvivalPolicy`](@ref).
"""
function survival_identification_certificate(
    unrolling::CausalDynamics.TemporalUnrolling,
    query::TemporalEffectQuery;
    nuisance_source::Symbol = :temporal_graph,
)
    id = identify(unrolling, query)
    return identification_certificate(
        id, Symbol(query.treatment), Symbol(query.outcome);
        adjustment = Symbol.(id.adjustment),
        mediators = Symbol[],
        nuisance_source = nuisance_source,
        temporal_lags = (treat_lag = query.t_treat, outcome_lag = query.t_outcome),
    )
end
