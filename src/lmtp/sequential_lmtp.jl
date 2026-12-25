"""Sequential (multi-time) LMTP via recursive outcome regression and cross-fitted EIF.

Implements a multi-time-point sequential regression + one-step EIF estimator for
modified treatment policies (Díaz et al., 2023) across continuous (`ShiftPolicy`),
categorical (`DiscreteTreatmentPolicy`), and mixed continuous/categorical
treatment sequences without requiring application-specific column names.

Numeric `A_t` uses [`ShiftPolicy`](@ref) with cross-fitted Gaussian conditional
density ratios at every time step ``t = 1, \\dots, T``. Unclamped additive
policies with `weight_truncation = false` return regular Wald intervals and
`inference_status = :available`; finite ratio caps report `:truncated_weights`,
and quantile-clamped policies withhold intervals (`:unsupported_continuous_policy`).
Categorical `A_t` uses [`DiscreteTreatmentPolicy`](@ref) values in `policies`
(dummy-coded Q, Díaz–Williams classification ratios at every time). Per-time
`policies` vectors may mix `ShiftPolicy` and `DiscreteTreatmentPolicy`.

# References

- Díaz, Williams, Hoffman & Schenck (2023), *JASA*, DOI `10.1080/01621459.2021.1955691` — sequential ID / EIF for LMTP
- Díaz & van der Laan (2012), *Biometrics* — stochastic / population interventions
- Pair ID with CausalDynamics `TemporalEffectQuery` + `unroll_temporal_dag`
"""

"""
    SequentialPolicy(treatments, outcome, baseline; time_vary, shift, policies)

Time-ordered treatments `A_1,…,A_T`, baseline covariates `L_0`, and optional
time-varying covariates `time_vary[t]` observed before `A_t`.

Empty `policies` selects the numeric `shift` path across all times. A nonempty
vector of [`DiscreteTreatmentPolicy`](@ref) and/or [`ShiftPolicy`](@ref)
(length `T`, or length 1 broadcast to every time) selects per-time factor recodes,
continuous shifts, or mixed continuous/categorical sequences.
"""
struct SequentialPolicy <: Estimand
    treatments::Vector{Symbol}
    outcome::Symbol
    baseline::Vector{Symbol}
    time_vary::Vector{Vector{Symbol}}
    shift::ShiftPolicy
    policies::Vector{AbstractMTPPolicy}
end

function SequentialPolicy(
    treatments::Vector{Symbol},
    outcome::Symbol,
    baseline::Vector{Symbol};
    time_vary::Vector{Vector{Symbol}} = [Symbol[] for _ in treatments],
    shift::ShiftPolicy = shift_policy_from_settings(),
    policies = AbstractMTPPolicy[],
)
    length(time_vary) == length(treatments) || throw(ArgumentError(
        "time_vary length ($(length(time_vary))) must match treatments ($(length(treatments)))",
    ))
    pols = _normalise_sequential_mixed_policies(policies, length(treatments); allow_empty = true)
    return SequentialPolicy(treatments, outcome, baseline, time_vary, shift, pols)
end

estimand_engine(::SequentialPolicy) = :sequential_lmtp

"""
    run_sequential_lmtp(data, treatments, outcome; baseline, time_vary, delta, folds, learners, learners_trt, shift, policies, trunc, weight_truncation, rng, handle_missing, cluster, fold_groups) -> NamedTuple

Recursive g-computation + cross-fitted sequential one-step EIF estimator
(Díaz et al., 2023) for continuous, categorical, and mixed treatment sequences.

Numeric exposures use `shift` (or per-time [`ShiftPolicy`](@ref) entries in
`policies`) with additive increment `delta` and cross-fitted Gaussian
conditional density ratios ``g_k(d_k^{-1}(A_k) \\mid H_k) / g_k(A_k \\mid H_k)``
at every time step ``k = 1, \\dots, T``. Categorical exposures use
[`DiscreteTreatmentPolicy`](@ref) entries in `policies` with 2n classification
density ratios conditioning on pre-treatment history `H_t` (discrete policy
functions receive baseline covariate context `W0`). Mixed sequences supply a
length-`T` `policies` vector pairing each `A_t` with `ShiftPolicy` or
`DiscreteTreatmentPolicy`.

Returns `estimate`, `se`, `ci_lower`, `ci_upper`, `ic`, `inference_status`,
per-time `ratios`, `q_policy`, `q_observed`, `score`, `ratio_diagnostics`,
`cumulative_weight_diagnostics`, `positivity`, and `n_changed`. Unclamped
continuous or mixed policies with `weight_truncation = false` and satisfied
positivity report `inference_status = :available`; `weight_truncation = true`
reports `:truncated_weights`, and quantile-clamped continuous policies report
`:unsupported_continuous_policy` with `NaN` SE and intervals.
For entirely categorical sequences, the uncapped route retains `:ok` on
success. A failed support check takes precedence over `:truncated_weights`.
`cumulative_weight_diagnostics` summarises the cumulative product weights
``W_i^{\\mathrm{cum}} = \\prod_{t=1}^T r_{i,t}`` across all visits (`ess`,
`ess_fraction`, `max_weight`, `max_squared_weight_share`, `concentrated`,
`warning_reason`), flagging concentration when `ess_fraction < 0.25` or
`max_squared_weight_share > 0.25`.
"""
function run_sequential_lmtp(
    data::DataFrame,
    treatments::Vector{Symbol},
    outcome::Symbol;
    baseline::Vector{Symbol},
    time_vary::Vector{Vector{Symbol}} = [Symbol[] for _ in treatments],
    delta::Real = 1.0,
    folds::Int = nrow(data) < 1 ? 2 : recommend_folds(nrow(data)),
    learners = recommend_learners(max(1, nrow(data))),
    learners_trt = (:logistic, :mean),
    lower_q = mtp_settings().lower_q,
    upper_q = mtp_settings().upper_q,
    shift::ShiftPolicy = additive_shift_policy(; lower_q = lower_q, upper_q = upper_q),
    policies = AbstractMTPPolicy[],
    rng::AbstractRNG = StableRNG(42),
    handle_missing::Symbol = :drop,
    trunc::Real = 10.0,
    weight_truncation::Bool = true,
    cluster::Union{Nothing, Symbol, AbstractVector} = nothing,
    fold_groups::Union{Nothing, AbstractVector} = nothing,
)
    validate_contrast_learners(learners; context = "run_sequential_lmtp")
    T = length(treatments)
    T >= 1 || throw(ArgumentError("need at least one treatment time"))
    length(time_vary) == T || throw(ArgumentError("time_vary length must equal treatments"))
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
    all_cols = unique(vcat(
        baseline,
        reduce(vcat, time_vary; init = Symbol[]),
        treatments,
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
        input_df, outcome, all_cols, handle_missing;
        rng = rng, rung = :L2, time_indexed = true,
    )
    data_clean, ipcw_w, extra_cols = miss
    input_rows = needs_row_idx ? collect(Int, data_clean[!, row_index_col]) : nothing
    needs_row_idx && select!(data_clean, Not(row_index_col))
    analysis_fold_groups = fold_groups === nothing ? nothing : collect(fold_groups[input_rows])
    n = nrow(data_clean)
    cluster_ids = resolve_cluster_ids(
        data_clean, cluster, n; input_n = nrow(data), input_rows = input_rows,
    )
    if cluster_ids !== nothing && any(ismissing, cluster_ids)
        throw(ArgumentError("cluster contains missing values"))
    end
    baseline = unique(vcat(baseline, extra_cols))
    pols = _normalise_sequential_mixed_policies(policies, T; allow_empty = true)
    kind = _validate_sequential_treatment_kinds(data_clean, treatments, pols)
    req_folds = max(2, folds)
    insufficient_clusters = (cluster_ids !== nothing && length(unique(cluster_ids)) < 2) ||
        (analysis_fold_groups !== nothing && length(unique(analysis_fold_groups)) < 2)
    if n < 2 || n < req_folds || insufficient_clusters
        empty_pos = (
            ok = true,
            empty_support = String[],
            n_observed_levels = Int[],
            n_policy_levels = Int[],
            times = NamedTuple[],
        )
        cluster_meta = _sequential_cluster_meta(cluster_ids)
        return with_missingness(merge((;
            estimate = NaN,
            se = NaN,
            ci_lower = NaN,
            ci_upper = NaN,
            ic = fill(NaN, n),
            influence = fill(NaN, n),
            inference_status = :insufficient_sample,
            n = n,
            times = T,
            delta = kind === :discrete ? NaN : Float64(delta),
            density_ratio = kind === :discrete ? :classification : (kind === :mixed ? :mixed : :gaussian),
            q_policy = [zeros(n) for _ in 1:T],
            q_observed = [zeros(n) for _ in 1:T],
            ratios = [ones(n) for _ in 1:T],
            score = fill(NaN, n),
            ratio_diagnostics = NamedTuple[],
            cumulative_weight_diagnostics = _cumulative_weight_diagnostics(Vector{Float64}[], 0),
            positivity = empty_pos,
            n_changed = 0,
        ), cluster_meta), miss.meta)
    end
    fold_sets = _discrete_lmtp_fold_sets(
        n, folds, rng;
        cluster_ids = cluster_ids, fold_groups = analysis_fold_groups,
    )
    if kind === :discrete
        discrete_pols = DiscreteTreatmentPolicy[p::DiscreteTreatmentPolicy for p in pols]
        return with_missingness(_run_sequential_discrete_lmtp(
            data_clean, treatments, outcome, baseline, time_vary, discrete_pols, ipcw_w;
            folds = folds, learners = learners, learners_trt = learners_trt,
            rng = rng, trunc = Float64(trunc), weight_truncation = weight_truncation,
            fold_sets = fold_sets, cluster_ids = cluster_ids,
        ), miss.meta)
    end
    step_policies = isempty(pols) ? AbstractMTPPolicy[shift for _ in 1:T] : pols
    return with_missingness(_run_sequential_continuous_or_mixed_lmtp(
        data_clean, treatments, outcome, baseline, time_vary, step_policies, ipcw_w;
        delta = Float64(delta), folds = folds, learners = learners,
        learners_trt = learners_trt, rng = rng, trunc = Float64(trunc),
        weight_truncation = weight_truncation, is_mixed = (kind === :mixed),
        fold_sets = fold_sets, cluster_ids = cluster_ids,
    ), miss.meta)
end

function run_sequential_lmtp(data::DataFrame, estimand::SequentialPolicy; kwargs...)
    kw = (; (p.first => p.second for p in pairs(kwargs) if p.first !== :policies)...)
    policies = haskey(kwargs, :policies) ? kwargs[:policies] : estimand.policies
    return run_sequential_lmtp(
        data, estimand.treatments, estimand.outcome;
        baseline = estimand.baseline,
        time_vary = estimand.time_vary,
        shift = estimand.shift,
        policies = policies,
        kw...,
    )
end

"""
    sequential_identification_certificate(unrolling, query; nuisance_source) -> IdentificationCertificate

Run CausalDynamics `identify` on a `TemporalUnrolling` with a
`TemporalEffectQuery`, then wrap the result for `plan_mtp` /
`execute_estimand`. Application code supplies column names separately
via [`SequentialPolicy`](@ref); this never invents sheep-specific symbols.
"""
function sequential_identification_certificate(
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

"""
    _normalise_sequential_mixed_policies(policies, T; allow_empty) -> Vector{AbstractMTPPolicy}

Accept a single [`DiscreteTreatmentPolicy`](@ref) or [`ShiftPolicy`](@ref)
(broadcast to every time), a length-`T` vector mixing them, or (when
`allow_empty`) an empty vector for the default numeric `shift` path.
"""
function _normalise_sequential_mixed_policies(policies, T::Int; allow_empty::Bool = false)
    pols = if policies isa AbstractMTPPolicy
        AbstractMTPPolicy[policies]
    else
        collect(AbstractMTPPolicy, policies)
    end
    if isempty(pols)
        allow_empty || throw(ArgumentError("sequential path requires at least one policy"))
        return AbstractMTPPolicy[]
    end
    for (t, p) in enumerate(pols)
        (p isa DiscreteTreatmentPolicy || p isa ShiftPolicy) || throw(ArgumentError(
            "sequential LMTP policies must be DiscreteTreatmentPolicy or ShiftPolicy; " *
            "got $(typeof(p)) at index $t",
        ))
    end
    if length(pols) == 1
        return AbstractMTPPolicy[pols[1] for _ in 1:T]
    end
    length(pols) == T || throw(ArgumentError(
        "policies length ($(length(pols))) must be 1 (broadcast to all times) or $T",
    ))
    return pols
end

"""Classify a treatment column as `:factor`, `:continuous`, `:integer`, or `:other`."""
function _sequential_treatment_kind(col)
    T = Base.nonmissingtype(eltype(col))
    (T <: AbstractString || T <: AbstractChar) && return :factor
    T <: AbstractFloat && return :continuous
    (T <: Integer || T <: Bool) && return :integer
    return :other
end

"""
    _validate_sequential_treatment_kinds(df, treatments, policies) -> Symbol

Return `:discrete` when all entries in `policies` are [`DiscreteTreatmentPolicy`](@ref),
`:numeric` when `policies` is empty or all entries are [`ShiftPolicy`](@ref), and
`:mixed` when per-time `policies` combine [`ShiftPolicy`](@ref) and
[`DiscreteTreatmentPolicy`](@ref). Rejects incompatible column/policy pairings and
categorical columns without `policies`.
"""
function _validate_sequential_treatment_kinds(
    df::DataFrame,
    treatments::Vector{Symbol},
    policies::Vector{DiscreteTreatmentPolicy},
)
    return _validate_sequential_treatment_kinds(
        df, treatments, AbstractMTPPolicy[p for p in policies],
    )
end

function _validate_sequential_treatment_kinds(
    df::DataFrame,
    treatments::Vector{Symbol},
    policies::Vector{AbstractMTPPolicy},
)
    kinds = [_sequential_treatment_kind(df[!, trt]) for trt in treatments]
    if isempty(policies)
        has_factor = any(==(:factor), kinds)
        if has_factor
            first_factor = treatments[findfirst(==(:factor), kinds)]
            throw(ArgumentError(
                "sequential LMTP treatment :$first_factor is categorical; " *
                "pass policies as a Vector of DiscreteTreatmentPolicy/ShiftPolicy for multi-time factor or mixed recodes, " *
                "or use run_discrete_lmtp for a single time point (T=1)",
            ))
        end
        has_other = any(==(:other), kinds)
        if has_other
            first_other = treatments[findfirst(==(:other), kinds)]
            throw(ArgumentError(
                "sequential LMTP treatment :$first_other has unsupported type $(typeof(df[!, first_other]))",
            ))
        end
        return :numeric
    end

    length(policies) == length(treatments) || throw(ArgumentError(
        "policies length ($(length(policies))) must match treatments ($(length(treatments)))",
    ))
    for (t, (trt, kind, pol)) in enumerate(zip(treatments, kinds, policies))
        if pol isa DiscreteTreatmentPolicy
            kind === :continuous && throw(ArgumentError(
                "sequential LMTP cannot mix DiscreteTreatmentPolicy with continuous treatment :$trt at time $t; " *
                "use ShiftPolicy for continuous A_t (got $(collect(zip(treatments, kinds))))",
            ))
            kind === :other && throw(ArgumentError(
                "sequential LMTP treatment :$trt at time $t has unsupported type for DiscreteTreatmentPolicy",
            ))
        elseif pol isa ShiftPolicy
            (kind === :continuous || kind === :integer) || throw(ArgumentError(
                "sequential LMTP ShiftPolicy at time $t requires a numeric treatment for :$trt; " *
                "got :$kind ($(collect(zip(treatments, kinds))))",
            ))
        else
            throw(ArgumentError(
                "unsupported sequential policy $(typeof(pol)) at time $t",
            ))
        end
    end
    all(p -> p isa DiscreteTreatmentPolicy, policies) && return :discrete
    all(p -> p isa ShiftPolicy, policies) && return :numeric
    return :mixed
end

"""
    _numeric_sequential_treatment(col, name) -> Vector{Float64}

Require a numeric exposure. Categorical columns must pass `policies` on
[`run_sequential_lmtp`](@ref) or use [`run_discrete_lmtp`](@ref) at T=1.
"""
function _numeric_sequential_treatment(col, name::Symbol)
    T = Base.nonmissingtype(eltype(col))
    if T <: AbstractString || T <: AbstractChar
        throw(ArgumentError(
            "sequential LMTP treatment :$name is categorical; " *
            "pass policies as a Vector{DiscreteTreatmentPolicy} for multi-time factor recodes, " *
            "or use run_discrete_lmtp for a single time point (T=1)",
        ))
    end
    try
        return Float64.(col)
    catch err
        throw(ArgumentError(
            "sequential LMTP treatment :$name must be numeric; " *
            "use run_discrete_lmtp for a single time point (T=1), " *
            "or policies for multi-time factor recodes. $(sprint(showerror, err))",
        ))
    end
end

"""
    _sequential_continuous_policy_values(a, delta, sp::ShiftPolicy) -> NamedTuple

Resolve natural/policy treatment vectors, quantile bounds, requested scalar shift,
and whether active clamping occurs on observations. Additive scales (`z`, `raw`,
`global_sd`, `stratum_sd`) with `lower_q <= 0.0 && upper_q >= 1.0` apply an
unclamped shift `a .+ req` without boundary clamping at the sample extrema.
"""
function _sequential_continuous_policy_values(
    a::Vector{Float64},
    delta::Float64,
    sp::ShiftPolicy,
)
    if sp.scale in ("z", "raw", "global_sd", "stratum_sd")
        req = if sp.scale == "raw"
            delta
        else
            s = std(a)
            (!isfinite(s) || s <= 0) ? 0.0 : delta * s
        end
        if sp.lower_q <= 0.0 && sp.upper_q >= 1.0
            return (
                a_nat = copy(a),
                a_pol = a .+ req,
                L = -Inf,
                U = Inf,
                req = req,
                clamped = false,
            )
        end
        L, U = exposure_bounds(a, sp.lower_q, sp.upper_q)
        a_nat = apply_policy_values(a, 0.0, sp)
        a_pol = apply_policy_values(a, delta, sp)
        clamped = any(eachindex(a)) do i
            !isapprox(a_nat[i], a[i]; atol = 1e-12) ||
                !isapprox(a_pol[i], a[i] + req; atol = 1e-12)
        end
        return (
            a_nat = a_nat,
            a_pol = a_pol,
            L = L,
            U = U,
            req = req,
            clamped = clamped,
        )
    end
    L, U = exposure_bounds(a, sp.lower_q, sp.upper_q)
    return (
        a_nat = apply_policy_values(a, 0.0, sp),
        a_pol = apply_policy_values(a, delta, sp),
        L = L,
        U = U,
        req = NaN,
        clamped = true,
    )
end

"""
    _run_sequential_continuous_or_mixed_lmtp(...) -> NamedTuple

Fold-outer sequential regression + cross-fitted sequential EIF (Díaz et al., 2023)
for continuous (`ShiftPolicy`) and mixed continuous/categorical (`ShiftPolicy` +
`DiscreteTreatmentPolicy`) treatment sequences.

At every time `t = 1, …, T`, continuous steps compute cross-fitted Gaussian
conditional density ratios ``g_t(d_t^{-1}(A_t) \\mid H_t) / g_t(A_t \\mid H_t)`` via
[`fit_exposure_density`](@ref), and discrete steps compute 2n classification
density ratios via [`_fit_discrete_density_ratio`](@ref).
"""
function _run_sequential_continuous_or_mixed_lmtp(
    data_clean::DataFrame,
    treatments::Vector{Symbol},
    outcome::Symbol,
    baseline::Vector{Symbol},
    time_vary::Vector{Vector{Symbol}},
    step_policies::Vector{AbstractMTPPolicy},
    ipcw_w;
    delta::Float64,
    folds::Int,
    learners,
    learners_trt,
    rng::AbstractRNG,
    trunc::Float64,
    weight_truncation::Bool,
    is_mixed::Bool,
    fold_sets::Union{Nothing, Vector{Vector{Int}}} = nothing,
    cluster_ids::Union{Nothing, AbstractVector} = nothing,
)
    T = length(treatments)
    weight_truncation && (trunc >= 1 || throw(ArgumentError("sequential truncation must be ≥ 1")))
    analysis = copy(data_clean)
    n = nrow(analysis)
    y = Float64.(analysis[!, outcome])

    is_discrete = Bool[p isa DiscreteTreatmentPolicy for p in step_policies]
    baseline_schema = fit_covariate_schema(analysis, baseline)
    W0 = isempty(baseline) ? zeros(n, 0) :
        Matrix{Float64}(_covariate_matrix(baseline_schema, analysis))

    a_nat = Vector{Vector}(undef, T)
    a_pol = Vector{Vector}(undef, T)
    a_obs_numeric = Vector{Vector{Float64}}(undef, T)
    has_clamping = falses(T)
    req_shifts = fill(NaN, T)
    bounds = fill((-Inf, Inf), T)
    treatment_levels = Vector{Vector{Any}}(undef, T)

    for t in 1:T
        trt = treatments[t]
        if is_discrete[t]
            pol = step_policies[t]::DiscreteTreatmentPolicy
            analysis[!, trt] = _factorise_treatment(analysis[!, trt])
            a_nat[t] = collect(analysis[!, trt])
            a_pol[t] = _factorise_treatment(apply_discrete_policy(a_nat[t], W0, pol))
            treatment_levels[t] = _canonical_treatment_levels(a_nat[t], pol)
        else
            sp = step_policies[t]::ShiftPolicy
            a = _numeric_sequential_treatment(analysis[!, trt], trt)
            analysis[!, trt] = a
            a_obs_numeric[t] = a
            resolved = _sequential_continuous_policy_values(a, delta, sp)
            a_nat[t] = resolved.a_nat
            a_pol[t] = resolved.a_pol
            bounds[t] = (resolved.L, resolved.U)
            req_shifts[t] = resolved.req
            has_clamping[t] = resolved.clamped
        end
    end

    schema_df = _pad_sequential_factor_levels(analysis, treatments, a_pol, is_discrete)
    fold_sets = fold_sets === nothing ? crossfit_indices(n, folds, rng; cluster = cluster_ids) : fold_sets

    histories = [
        unique(vcat(
            baseline,
            reduce(vcat, time_vary[1:t]; init = Symbol[]),
            treatments[1:t],
        )) for t in 1:T
    ]
    history_schemas = [fit_covariate_schema(schema_df, histories[t]) for t in 1:T]
    policy_history = [
        unique(vcat(
            baseline,
            reduce(vcat, time_vary[1:t]; init = Symbol[]),
            treatments[1:(t - 1)],
        )) for t in 1:T
    ]

    policy_design = Vector{Matrix{Float64}}(undef, T)
    exposure_models = Vector{Union{Nothing, ExposureDensity}}(undef, T)
    learners_exp = any(l -> l === :logistic || l === :multinomial, learners_trt) ?
        learners : learners_trt

    for t in 1:T
        if is_discrete[t]
            ph_schema = fit_covariate_schema(schema_df, policy_history[t])
            policy_design[t] = isempty(policy_history[t]) ? zeros(n, 0) :
                Matrix{Float64}(_covariate_matrix(ph_schema, analysis))
            exposure_models[t] = nothing
        else
            exposure_models[t] = fit_exposure_density(
                analysis, treatments[t], policy_history[t], folds, rng;
                learners = learners_exp, fold_sets = fold_sets,
            )
        end
    end

    Q_policy = [zeros(n) for _ in 1:T]
    Q_observed = [zeros(n) for _ in 1:T]
    ratios = [ones(n) for _ in 1:T]

    for (fold_i, test_idx) in enumerate(fold_sets)
        train_idx = _complement_indices(n, test_idx)
        train = analysis[train_idx, :]
        block = analysis[test_idx, :]
        qnext_train = copy(y[train_idx])
        for t in T:-1:1
            hist = histories[t]
            sl = _fit_sl_outcome(
                train, hist, qnext_train;
                treatment = nothing, learners = learners, rng = rng,
                schema = history_schemas[t],
            )
            Q_observed[t][test_idx] .= _predict_sl(sl, block, hist; treatment = nothing)
            cf = _counterfactual_frame(block, treatments[t], a_pol[t][test_idx])
            Q_policy[t][test_idx] .= _predict_sl(sl, cf, hist; treatment = nothing)

            if t > 1
                cf_train = _counterfactual_frame(train, treatments[t], a_pol[t][train_idx])
                qnext_train = _predict_sl(sl, cf_train, hist; treatment = nothing)
            end

            if is_discrete[t]
                pol = step_policies[t]::DiscreteTreatmentPolicy
                clf = _fit_discrete_density_ratio(
                    a_nat[t][train_idx], a_pol[t][train_idx],
                    policy_design[t][train_idx, :], treatment_levels[t];
                    learners = learners_trt, rng = rng,
                )
                ratios[t][test_idx] .= _ratio_from_discrete_classifier(
                    clf, a_nat[t][test_idx],
                    policy_design[t][test_idx, :], treatment_levels[t];
                    trunc = trunc, mtp = pol.mtp,
                    a_policy = a_pol[t][test_idx],
                    support_mask = _discrete_policy_support(
                        a_nat[t][test_idx], W0[test_idx, :], pol;
                        natural_levels = treatment_levels[t],
                    ),
                    weight_truncation = weight_truncation,
                )
            else
                exp_mod = exposure_models[t]::ExposureDensity
                sl_a = exp_mod.fold_models[fold_i]
                μ_tr = Vector{Float64}(predict_super_learner(sl_a, exp_mod.W[train_idx, :]))
                μ_te = Vector{Float64}(predict_super_learner(sl_a, exp_mod.W[test_idx, :]))
                σ_fold = robust_residual_sd(a_obs_numeric[t][train_idx] .- μ_tr)
                if has_clamping[t]
                    L_t, U_t = bounds[t]
                    req_t = isfinite(req_shifts[t]) ? req_shifts[t] :
                        mean(a_pol[t][test_idx] .- a_nat[t][test_idx])
                    ratios[t][test_idx] .= _mtp_clever_covariate_clamp_aware(
                        a_obs_numeric[t][test_idx], μ_te, σ_fold, req_t, L_t, U_t,
                    )
                elseif weight_truncation
                    ratios[t][test_idx] .= _mtp_clever_covariate_gaussian(
                        a_obs_numeric[t][test_idx], a_pol[t][test_idx], μ_te, σ_fold,
                    )
                else
                    ratios[t][test_idx] .= _mtp_clever_covariate_gaussian_uncapped(
                        a_obs_numeric[t][test_idx], a_pol[t][test_idx], μ_te, σ_fold,
                    )
                end
            end
        end
    end

    if weight_truncation
        for t in 1:T
            is_discrete[t] && continue
            ratios[t] = prepare_clever_covariate(
                ratios[t]; trunc = trunc, stabilize = !has_clamping[t],
            )
        end
    end

    score, ratio_diagnostics = _assemble_sequential_eif_score(
        Q_policy, Q_observed, ratios, y, policy_history,
    )
    cumulative_weight_diagnostics = _cumulative_weight_diagnostics(ratios, n)

    discrete_idx = findall(is_discrete)
    pos = isempty(discrete_idx) ? (
        ok = true,
        empty_support = String[],
        n_observed_levels = Int[],
        n_policy_levels = Int[],
        times = NamedTuple[],
    ) : _sequential_discrete_positivity(a_nat[discrete_idx], a_pol[discrete_idx])
    pos_ok = pos.ok && !any(t -> all(iszero, ratios[t]), 1:T)

    n_changed = sum(1:T) do t
        if is_discrete[t]
            count(string.(a_nat[t]) .!= string.(a_pol[t]))
        else
            count(i -> !isapprox(a_obs_numeric[t][i], a_pol[t][i]; atol = 1e-12), 1:n)
        end
    end

    if _uses_ipcw_weights(ipcw_w)
        w_summary = weighted_influence_summary(score, ipcw_w)
        estimate = w_summary.estimate
        ic_raw = w_summary.ic
        se_iid = w_summary.se
    else
        estimate = mean(score)
        ic_raw = score .- estimate
        se_iid = n > 1 ? std(ic_raw; corrected = true) / sqrt(n) : NaN
    end

    if cluster_ids !== nothing
        n_clusters = length(unique(cluster_ids))
        se_raw = sqrt(max(
            cluster_robust_variance(ic_raw; cluster = cluster_ids) * n_clusters / (n_clusters - 1),
            0.0,
        ))
        crit = quantile(Distributions.TDist(n_clusters - 1), 0.975)
        ci_lo_raw, ci_hi_raw = estimate - crit * se_raw, estimate + crit * se_raw
    else
        se_raw = se_iid
        ci_lo_raw, ci_hi_raw = wald_ci(estimate, se_raw)
    end

    any_clamped = any(has_clamping)
    severe_concentration = _is_severe_weight_concentration(cumulative_weight_diagnostics)
    inference_status = if !pos_ok
        :positivity_violation
    elseif any_clamped
        :unsupported_continuous_policy
    elseif weight_truncation
        :truncated_weights
    elseif severe_concentration
        :concentrated_weights
    else
        :available
    end

    if inference_status === :available
        se = se_raw
        ci_lower, ci_upper = ci_lo_raw, ci_hi_raw
        ic = ic_raw
    elseif inference_status === :concentrated_weights
        ci_lower = NaN
        ci_upper = NaN
        se = cumulative_weight_diagnostics.ess < 2.0 ? NaN : se_raw
        ic = cumulative_weight_diagnostics.ess < 2.0 ? fill(NaN, n) : ic_raw
    else
        se = NaN
        ci_lower = NaN
        ci_upper = NaN
        ic = fill(NaN, n)
    end

    cluster_meta = _sequential_cluster_meta(cluster_ids)
    return merge((
        estimate = estimate,
        se = se,
        ci_lower = ci_lower,
        ci_upper = ci_upper,
        ic = ic,
        influence = ic,
        inference_status = inference_status,
        n = n,
        times = T,
        delta = delta,
        density_ratio = is_mixed ? :mixed : :gaussian,
        q_policy = Q_policy,
        q_observed = Q_observed,
        ratios = ratios,
        score = score,
        ratio_diagnostics = ratio_diagnostics,
        cumulative_weight_diagnostics = cumulative_weight_diagnostics,
        positivity = pos,
        n_changed = n_changed,
    ), cluster_meta)
end

"""
    _run_sequential_discrete_lmtp(...) -> NamedTuple

Fold-outer sequential regression with dummy-coded factor treatments and classification
density ratios at each time. Every backward regression within a fold uses nuisance
targets constructed exclusively from that fold's training rows. Mixed sequences use
`_run_sequential_continuous_or_mixed_lmtp`.
"""
function _run_sequential_discrete_lmtp(
    data_clean::DataFrame,
    treatments::Vector{Symbol},
    outcome::Symbol,
    baseline::Vector{Symbol},
    time_vary::Vector{Vector{Symbol}},
    policies::Vector{DiscreteTreatmentPolicy},
    ipcw_w;
    folds::Int,
    learners,
    learners_trt,
    rng::AbstractRNG,
    trunc::Float64,
    weight_truncation::Bool,
    fold_sets::Union{Nothing, Vector{Vector{Int}}} = nothing,
    cluster_ids::Union{Nothing, AbstractVector} = nothing,
)
    T = length(treatments)
    !weight_truncation || trunc >= 1 || throw(ArgumentError("sequential discrete truncation must be ≥ 1"))
    analysis = copy(data_clean)
    for trt in treatments
        analysis[!, trt] = _factorise_treatment(analysis[!, trt])
    end
    n = nrow(analysis)
    y = Float64.(analysis[!, outcome])
    a_nat = Vector{Vector}(undef, T)
    a_pol = Vector{Vector}(undef, T)
    policy_history = Vector{Vector{Symbol}}(undef, T)
    policy_design = Vector{Matrix{Float64}}(undef, T)
    baseline_schema = fit_covariate_schema(analysis, baseline)
    W0 = isempty(baseline) ? zeros(n, 0) :
        Matrix{Float64}(_covariate_matrix(baseline_schema, analysis))
    for t in 1:T
        a_nat[t] = collect(analysis[!, treatments[t]])
        policy_history[t] = unique(vcat(
            baseline,
            reduce(vcat, time_vary[1:t]; init = Symbol[]),
            treatments[1:(t - 1)],
        ))
        history_schema = fit_covariate_schema(analysis, policy_history[t])
        policy_design[t] = isempty(policy_history[t]) ? zeros(n, 0) :
            Matrix{Float64}(_covariate_matrix(history_schema, analysis))
        a_pol[t] = _factorise_treatment(
            apply_discrete_policy(a_nat[t], W0, policies[t]),
        )
    end

    schema_df = _pad_sequential_factor_levels(analysis, treatments, a_pol)
    fold_sets = fold_sets === nothing ? crossfit_indices(n, folds, rng; cluster = cluster_ids) : fold_sets
    Q_policy = [zeros(n) for _ in 1:T]
    Q_observed = [zeros(n) for _ in 1:T]
    ratios = [ones(n) for _ in 1:T]

    # Histories, outcome schemas and treatment levels depend only on `t`, so fit
    # them once rather than once per (fold, t) pair.
    histories = [
        unique(vcat(
            baseline,
            reduce(vcat, time_vary[1:t]; init = Symbol[]),
            treatments[1:t],
        )) for t in 1:T
    ]
    history_schemas = [fit_covariate_schema(schema_df, histories[t]) for t in 1:T]
    treatment_levels = [_canonical_treatment_levels(a_nat[t], policies[t]) for t in 1:T]

    for test_idx in fold_sets
        train_idx = _complement_indices(n, test_idx)
        train = analysis[train_idx, :]
        block = analysis[test_idx, :]
        qnext_train = copy(y[train_idx])
        for t in T:-1:1
            hist = histories[t]
            levels = treatment_levels[t]
            sl = _fit_sl_outcome(
                train, hist, qnext_train;
                treatment = nothing, learners = learners, rng = rng,
                schema = history_schemas[t],
            )
            Q_observed[t][test_idx] .= _predict_sl(sl, block, hist; treatment = nothing)
            cf = _counterfactual_frame(block, treatments[t], a_pol[t][test_idx])
            Q_policy[t][test_idx] .= _predict_sl(sl, cf, hist; treatment = nothing)

            if t > 1
                cf_train = _counterfactual_frame(train, treatments[t], a_pol[t][train_idx])
                qnext_train = _predict_sl(sl, cf_train, hist; treatment = nothing)
            end

            clf = _fit_discrete_density_ratio(
                a_nat[t][train_idx], a_pol[t][train_idx],
                policy_design[t][train_idx, :], levels;
                learners = learners_trt, rng = rng,
            )
            ratios[t][test_idx] .= _ratio_from_discrete_classifier(
                clf, a_nat[t][test_idx],
                policy_design[t][test_idx, :], levels;
                trunc = trunc, mtp = policies[t].mtp, weight_truncation = weight_truncation,
                a_policy = a_pol[t][test_idx],
                support_mask = _discrete_policy_support(
                    a_nat[t][test_idx], W0[test_idx, :], policies[t];
                    natural_levels = levels,
                ),
            )
        end
    end

    score, ratio_diagnostics = _assemble_sequential_eif_score(
        Q_policy, Q_observed, ratios, y, policy_history,
    )
    cumulative_weight_diagnostics = _cumulative_weight_diagnostics(ratios, n)

    pos = _sequential_discrete_positivity(a_nat, a_pol)
    n_changed = sum(t -> count(string.(a_nat[t]) .!= string.(a_pol[t])), 1:T)
    summary = _summarise_sequential_score(score, ipcw_w, n, T; cluster_ids = cluster_ids)
    severe_concentration = _is_severe_weight_concentration(cumulative_weight_diagnostics)
    if !pos.ok || weight_truncation
        nan_ic = fill(NaN, n)
        summary = merge(summary, (
            se = NaN,
            ci_lower = NaN,
            ci_upper = NaN,
            ic = nan_ic,
            influence = nan_ic,
            inference_status = !pos.ok ? :positivity_violation : :truncated_weights,
        ))
    elseif severe_concentration
        keep_se = cumulative_weight_diagnostics.ess >= 2.0
        ic_out = keep_se ? summary.ic : fill(NaN, n)
        summary = merge(summary, (
            se = keep_se ? summary.se : NaN,
            ci_lower = NaN,
            ci_upper = NaN,
            ic = ic_out,
            influence = ic_out,
            inference_status = :concentrated_weights,
        ))
    end
    cluster_meta = _sequential_cluster_meta(cluster_ids)
    return merge(summary, cluster_meta, (;
        density_ratio = :classification,
        q_policy = Q_policy,
        q_observed = Q_observed,
        ratios = ratios,
        score = score,
        ratio_diagnostics = ratio_diagnostics,
        cumulative_weight_diagnostics = cumulative_weight_diagnostics,
        positivity = pos,
        n_changed = n_changed,
    ))
end

const _SequentialCumWeightDiag = @NamedTuple{
    ess::Float64,
    ess_fraction::Float64,
    max_weight::Float64,
    max_squared_weight_share::Float64,
    concentrated::Bool,
    warning_reason::Union{Nothing, String},
}

"""
    _cumulative_weight_diagnostics(ratios, n) -> NamedTuple

Summarise concentration of the cumulative product weights
``W_i^{\\mathrm{cum}} = \\prod_{t=1}^T r_{i,t}`` across all visits (`ess`,
`ess_fraction`, `max_weight`, `max_squared_weight_share`, `concentrated`,
`warning_reason`). Flags `concentrated = true` when `ess_fraction < 0.25` or
`max_squared_weight_share > 0.25`.
"""
function _cumulative_weight_diagnostics(ratios::Vector{Vector{Float64}}, n::Int)
    if n <= 0 || isempty(ratios)
        return _SequentialCumWeightDiag((0.0, 0.0, 0.0, 0.0, false, nothing))
    end
    w = ones(Float64, n)
    for r in ratios
        w .*= r
    end
    if !all(isfinite, w)
        return _SequentialCumWeightDiag((
            0.0, 0.0, NaN, NaN, true,
            "Cumulative treatment weights contain non-finite values.",
        ))
    end
    denom = sum(abs2, w)
    total = sum(w)
    max_weight = maximum(w)
    if denom <= 0.0
        return _SequentialCumWeightDiag((
            0.0, 0.0, max_weight, 0.0, true,
            "Cumulative treatment weights have zero squared norm (ess_fraction = 0.0 < 0.25).",
        ))
    end
    ess = (total^2) / denom
    ess_fraction = ess / n
    max_squared_weight_share = maximum(abs2, w) / denom
    reasons = String[]
    if ess_fraction < 0.25
        push!(reasons, "ess_fraction = $(round(ess_fraction; digits = 3)) < 0.25")
    end
    if max_squared_weight_share > 0.25
        push!(reasons, "max_squared_weight_share = $(round(max_squared_weight_share; digits = 3)) > 0.25")
    end
    concentrated = !isempty(reasons)
    warning_reason = concentrated ?
        "Cumulative treatment weights are concentrated (" * join(reasons, "; ") *
        "); interval tails may be miscalibrated even when variance ratios are near 1." :
        nothing
    return _SequentialCumWeightDiag((
        ess, ess_fraction, max_weight, max_squared_weight_share,
        concentrated, warning_reason,
    ))
end

"""
    _assemble_sequential_eif_score(Q_policy, Q_observed, ratios, y, policy_history) -> (score, ratio_diagnostics)

Compute the cross-fitted sequential one-step score
``m_{1,i} + \\sum_{t=1}^T r_{i,t} (m_{t+1,i} - \\hat{m}_t(A_{i,t}, H_{i,t}))``
with ``m_{T+1,i} = Y_i`` and ``r_{i,t} = \\prod_{k=1}^t \\text{ratios}[k][i]``,
together with per-time density-ratio summary diagnostics.
"""
function _assemble_sequential_eif_score(
    Q_policy::Vector{Vector{Float64}},
    Q_observed::Vector{Vector{Float64}},
    ratios::Vector{Vector{Float64}},
    y::Vector{Float64},
    policy_history::Vector{Vector{Symbol}},
)
    T = length(ratios)
    n = length(y)
    score = copy(Q_policy[1])
    cumulative_ratio = ones(n)
    ratio_diagnostics = NamedTuple[]
    for t in 1:T
        cumulative_ratio .*= ratios[t]
        Q_next = t == T ? y : Q_policy[t + 1]
        score .+= cumulative_ratio .* (Q_next .- Q_observed[t])
        r = ratios[t]
        denom = sum(abs2, r)
        ess = denom > 0 ? sum(r)^2 / denom : 0.0
        push!(ratio_diagnostics, (
            time = t,
            history = copy(policy_history[t]),
            mean = mean(r),
            minimum = minimum(r),
            maximum = maximum(r),
            effective_sample_size = ess,
            cumulative_maximum = maximum(cumulative_ratio),
        ))
    end
    return score, ratio_diagnostics
end

"""
    _pad_sequential_factor_levels(df, treatments, a_pol, is_discrete) -> DataFrame

Append one synthetic row per distinct counterfactual level in `a_pol[t]` for each
discrete `treatments[t]`, so fitted outcome schemas include all policy-assigned factor levels.
"""
function _pad_sequential_factor_levels(
    df::DataFrame,
    treatments::Vector{Symbol},
    a_pol,
    is_discrete::AbstractVector{Bool} = trues(length(treatments)),
)
    extras = DataFrame[]
    template = df[1:1, :]
    for (t, trt) in enumerate(treatments)
        is_discrete[t] || continue
        for lev in unique(a_pol[t])
            row = copy(template)
            row[1, trt] = lev
            push!(extras, row)
        end
    end
    return isempty(extras) ? df : vcat(df, extras...)
end

"""Combine per-time [`discrete_positivity`](@ref) reports."""
function _sequential_discrete_positivity(a_nat, a_pol)
    parts = [discrete_positivity(a_nat[t], a_pol[t]) for t in eachindex(a_nat)]
    empty_support = reduce(vcat, (p.empty_support for p in parts); init = String[])
    return (
        ok = all(p.ok for p in parts),
        empty_support = empty_support,
        n_observed_levels = map(p -> p.n_observed_levels, parts),
        n_policy_levels = map(p -> p.n_policy_levels, parts),
        times = parts,
    )
end

"""
    _summarise_sequential_score(score, ipcw_w, n, T) -> NamedTuple

Finite-sample summary of the discrete sequential one-step `score`: IPCW-weighted sandwich or i.i.d. `mean`/`std`
with Wald interval, `inference_status = :ok`, and `delta = NaN` (contrast fixed by policies, not a scalar MTP δ).
"""
function _sequential_cluster_meta(cluster_ids::Union{Nothing, AbstractVector})
    cluster_ids === nothing && return NamedTuple()
    n_clusters = length(unique(cluster_ids))
    return (;
        covariance_kind = :cluster,
        cluster = cluster_ids,
        inference_df = n_clusters > 1 ? n_clusters - 1 : NaN,
        n_clusters = n_clusters,
    )
end

function _is_severe_weight_concentration(cwd)
    return cwd.concentrated && (
        !isfinite(cwd.max_squared_weight_share) ||
        cwd.max_squared_weight_share > 0.5 ||
        cwd.ess < 2.0 ||
        !isfinite(cwd.max_weight) ||
        cwd.max_weight > 1e3
    )
end

function _summarise_sequential_score(
    score,
    ipcw_w,
    n::Int,
    T::Int;
    cluster_ids::Union{Nothing, AbstractVector} = nothing,
)
    if _uses_ipcw_weights(ipcw_w)
        summary = weighted_influence_summary(score, ipcw_w)
        estimate = summary.estimate
        se_iid = summary.se
        influence = summary.ic
    else
        estimate = mean(score)
        influence = score .- estimate
        se_iid = n > 1 ? std(influence) / sqrt(n) : NaN
    end
    if cluster_ids !== nothing
        n_clusters = length(unique(cluster_ids))
        se = sqrt(max(
            cluster_robust_variance(influence; cluster = cluster_ids) * n_clusters / (n_clusters - 1),
            0.0,
        ))
        crit = quantile(Distributions.TDist(n_clusters - 1), 0.975)
        ci_lower, ci_upper = estimate - crit * se, estimate + crit * se
    else
        se = se_iid
        ci_lower, ci_upper = wald_ci(estimate, se)
    end
    return (
        estimate = estimate,
        se = se,
        ci_lower = ci_lower,
        ci_upper = ci_upper,
        inference_status = :ok,
        ic = influence,
        influence = influence,
        n = n,
        times = T,
        delta = NaN,
    )
end
