"""Bridge from CausalDynamics `PathCertificate` to CausalTargeted discrete/continuous LMTP."""

"""
    PathEstimationPlan

Targeted estimation plan gated by a `CausalDynamics.PathCertificate` and an
explicit discrete-grid recoverability declaration for `obs_schedule`.

Fields:
- `cert`: underlying `CausalDynamics.PathCertificate`
- `obs_schedule`: strictly increasing observation timestamps (`Vector{Float64}`)
- `recoverability_assumed`: whether discrete-grid recoverability from `obs_schedule`
  was explicitly declared (`false` blocks execution due to potential sampling aliasing)
- `allow_conditional`: whether `:conditional` path certificates (with `:assumed` or
  `:unresolved` obligations) are permitted (`false` blocks execution)
- `status`: `:ready` or `:blocked`
- `reason`: human-readable explanation when `status === :blocked` (empty when `:ready`)
- `treatment`: treatment column `Symbol` (or `nothing` if not declared/inferred)
- `outcome`: outcome column `Symbol` (or `nothing` if not declared/inferred)
- `covariates`: baseline / adjustment column symbols (`Vector{Symbol}`)
- `assumptions`: declared proof and discretisation assumptions (`Vector{String}`)
"""
struct PathEstimationPlan{C <: CausalDynamics.PathCertificate}
    cert::C
    obs_schedule::Vector{Float64}
    recoverability_assumed::Bool
    allow_conditional::Bool
    status::Symbol
    reason::String
    treatment::Union{Nothing, Symbol}
    outcome::Union{Nothing, Symbol}
    covariates::Vector{Symbol}
    assumptions::Vector{String}
end

function Base.show(io::IO, plan::PathEstimationPlan)
    trt_str = plan.treatment === nothing ? "?" : ":$(plan.treatment)"
    out_str = plan.outcome === nothing ? "?" : ":$(plan.outcome)"
    print(
        io,
        "PathEstimationPlan(", trt_str, " → ", out_str,
        ", status=:", plan.status,
        ", grid_n=", length(plan.obs_schedule),
        ", recoverability_assumed=", plan.recoverability_assumed,
        ", allow_conditional=", plan.allow_conditional,
        ", covariates=", length(plan.covariates),
        ")",
    )
end

function _infer_path_cert_treatment(cert::CausalDynamics.PathCertificate)::Union{Nothing, Symbol}
    ctx = cert.context
    if hasproperty(ctx, :domain)
        dom = getproperty(ctx, :domain)
        if hasproperty(dom, :target)
            tgt = getproperty(dom, :target)
            tgt isa Symbol && return tgt
            tgt isa Tuple && length(tgt) == 1 && first(tgt) isa Symbol && return first(tgt)
        end
    end
    if hasproperty(ctx, :scope)
        sc = getproperty(ctx, :scope)
        if hasproperty(sc, :domain)
            dom = getproperty(sc, :domain)
            if hasproperty(dom, :target)
                tgt = getproperty(dom, :target)
                tgt isa Symbol && return tgt
                tgt isa Tuple && length(tgt) == 1 && first(tgt) isa Symbol && return first(tgt)
            end
        end
    end
    return nothing
end

function _infer_path_cert_outcome(cert::CausalDynamics.PathCertificate)::Union{Nothing, Symbol}
    ctx = cert.context
    if hasproperty(ctx, :outcome)
        out = getproperty(ctx, :outcome)
        out isa Symbol && return out
        out isa Tuple && length(out) == 1 && first(out) isa Symbol && return first(out)
    end
    if hasproperty(ctx, :scope)
        sc = getproperty(ctx, :scope)
        if hasproperty(sc, :outcome)
            out = getproperty(sc, :outcome)
            out isa Symbol && return out
            out isa Tuple && length(out) == 1 && first(out) isa Symbol && return first(out)
        end
    end
    return nothing
end

function _validate_obs_schedule(obs_schedule::AbstractVector{<:Real})::Vector{Float64}
    isempty(obs_schedule) && throw(ArgumentError("obs_schedule must be non-empty"))
    sched = Vector{Float64}(undef, length(obs_schedule))
    @inbounds for i in eachindex(obs_schedule)
        v = Float64(obs_schedule[i])
        isfinite(v) || throw(ArgumentError(
            "obs_schedule must contain only finite timestamps; got $(obs_schedule[i]) at index $i",
        ))
        sched[i] = v
    end
    @inbounds for i in 1:(length(sched) - 1)
        sched[i] < sched[i + 1] || throw(ArgumentError(
            "obs_schedule must be strictly increasing; got $(sched[i]) >= $(sched[i + 1]) at index $i",
        ))
    end
    return sched
end

"""
    plan_path_estimation(
        cert::CausalDynamics.PathCertificate,
        obs_schedule::AbstractVector{<:Real};
        recoverability_assumed::Bool = false,
        allow_conditional::Bool = false,
        treatment::Union{Nothing, Symbol} = nothing,
        outcome::Union{Nothing, Symbol} = nothing,
        covariates::AbstractVector{Symbol} = Symbol[],
    ) -> PathEstimationPlan

Bridge a continuous-time path-level identification certificate
(`CausalDynamics.PathCertificate`) to an executable [`PathEstimationPlan`](@ref).

Two strict safety gates are enforced before setting `status = :ready`:

1. **Conditional/contradicted proof gate:** contradicted (`:contradicted`) and
   unverified (`:unverified`) certificates are always blocked (`status = :blocked`).
   Conditional certificates (`:conditional`, carrying `:unresolved` or `:assumed`
   obligations) are blocked unless `allow_conditional = true`.
2. **Observation-grid recoverability gate:** continuous-time path identification
   does not imply discrete-grid recoverability from `obs_schedule` (due to
   sampling aliasing and unobserved inter-sample feedback). Plans remain `:blocked`
   unless `recoverability_assumed = true` is explicitly declared.
"""
function plan_path_estimation(
    cert::CausalDynamics.PathCertificate,
    obs_schedule::AbstractVector{<:Real};
    recoverability_assumed::Bool = false,
    allow_conditional::Bool = false,
    treatment::Union{Nothing, Symbol} = nothing,
    outcome::Union{Nothing, Symbol} = nothing,
    covariates::AbstractVector{Symbol} = Symbol[],
)
    sched = _validate_obs_schedule(obs_schedule)
    covs = collect(Symbol, covariates)
    eff_trt = treatment === nothing ? _infer_path_cert_treatment(cert) : treatment
    eff_out = outcome === nothing ? _infer_path_cert_outcome(cert) : outcome

    cert_status = CausalDynamics.certificate_status(cert)
    reasons = String[]

    if cert_status === :contradicted
        contradicted_keys = [string(o.key) for o in cert.obligations if o.state === :contradicted]
        push!(
            reasons,
            "PathCertificate is contradicted (obligations: $(join(contradicted_keys, ", "))); " *
            "estimation is refused even when allow_conditional=true.",
        )
    elseif cert_status === :unverified
        push!(
            reasons,
            "PathCertificate check did not pass (status=:unverified, checked=$(cert.checked)); " *
            "graphical/do-calculus identification is not established.",
        )
    elseif cert_status === :conditional && !allow_conditional
        pending_keys = [string(o.key) for o in cert.obligations if o.state !== :established]
        push!(
            reasons,
            "PathCertificate is conditional with undischarged obligations " *
            "($(join(pending_keys, ", "))); pass allow_conditional=true to accept " *
            "these premises explicitly.",
        )
    end

    if !recoverability_assumed
        push!(
            reasons,
            "Continuous-time path identification does not imply discrete-grid recoverability " *
            "on obs_schedule (potential sampling aliasing); declare recoverability_assumed=true " *
            "explicitly to proceed.",
        )
    end

    status = isempty(reasons) ? :ready : :blocked
    reason = join(reasons, " ")

    assumptions = copy(CausalDynamics.certificate_assumptions(cert))
    if cert_status === :conditional && allow_conditional
        push!(assumptions, "Conditional path proof explicitly accepted (allow_conditional=true).")
    end
    if recoverability_assumed
        push!(
            assumptions,
            "Discrete-grid recoverability explicitly assumed on obs_schedule " *
            "(length=$(length(sched)), [$(first(sched)), $(last(sched))]); no unmodelled sampling aliasing.",
        )
    else
        push!(assumptions, "Discrete-grid recoverability on obs_schedule not yet declared.")
    end

    return PathEstimationPlan(
        cert,
        sched,
        recoverability_assumed,
        allow_conditional,
        status,
        reason,
        eff_trt,
        eff_out,
        covs,
        assumptions,
    )
end

function plan_path_estimation(
    deriv::CausalDynamics.PathDerivation,
    obs_schedule::AbstractVector{<:Real};
    treatment::Union{Nothing, Symbol} = nothing,
    outcome::Union{Nothing, Symbol} = nothing,
    kwargs...,
)
    eff_trt = if treatment !== nothing
        treatment
    elseif length(deriv.query.intervention) == 1
        only(deriv.query.intervention)
    else
        nothing
    end
    eff_out = if outcome !== nothing
        outcome
    elseif length(deriv.query.outcome) == 1
        only(deriv.query.outcome)
    else
        nothing
    end
    return plan_path_estimation(
        deriv.certificate,
        obs_schedule;
        treatment = eff_trt,
        outcome = eff_out,
        kwargs...,
    )
end

"""
    execute_path_plan(
        plan::PathEstimationPlan,
        data::AbstractDataFrame;
        method::Symbol = :discrete_lmtp,
        treatment::Union{Nothing, Symbol} = nothing,
        outcome::Union{Nothing, Symbol} = nothing,
        covariates::Union{Nothing, AbstractVector{Symbol}} = nothing,
        policy = nothing,
        arm_hi = nothing,
        arm_ref = nothing,
        levels = nothing,
        kwargs...,
    )

Execute a ready [`PathEstimationPlan`](@ref) over observed discrete-grid data.
Refuses `:blocked` plans with an `ArgumentError`.

- `method = :discrete_lmtp`: delegates to [`run_discrete_lmtp_contrast`](@ref) (when
  `arm_hi` and `arm_ref` are provided) or [`run_discrete_lmtp`](@ref) (when `policy`
  is provided).
- `method = :lmtp_grid`: delegates to [`run_lmtp_grid`](@ref) for continuous
  treatments over `plan.covariates`.
"""
function execute_path_plan(
    plan::PathEstimationPlan,
    data::AbstractDataFrame;
    method::Symbol = :discrete_lmtp,
    treatment::Union{Nothing, Symbol} = nothing,
    outcome::Union{Nothing, Symbol} = nothing,
    covariates::Union{Nothing, AbstractVector{Symbol}} = nothing,
    policy = nothing,
    arm_hi = nothing,
    arm_ref = nothing,
    levels = nothing,
    kwargs...,
)
    plan.status === :ready || throw(ArgumentError(
        "PathEstimationPlan is blocked (status=:$(plan.status)): $(plan.reason)",
    ))
    method in (:discrete_lmtp, :lmtp_grid) || throw(ArgumentError(
        "method must be :discrete_lmtp or :lmtp_grid; got :$method",
    ))

    trt = something(treatment, plan.treatment, Some(nothing))
    out = something(outcome, plan.outcome, Some(nothing))
    trt === nothing && throw(ArgumentError(
        "treatment column symbol must be declared on PathEstimationPlan or passed to execute_path_plan",
    ))
    out === nothing && throw(ArgumentError(
        "outcome column symbol must be declared on PathEstimationPlan or passed to execute_path_plan",
    ))
    covs = covariates === nothing ? plan.covariates : collect(Symbol, covariates)

    df = data isa DataFrame ? data : DataFrame(data)
    hasproperty(df, trt) || throw(ArgumentError("treatment column :$trt not found in data"))
    hasproperty(df, out) || throw(ArgumentError("outcome column :$out not found in data"))
    for c in covs
        hasproperty(df, c) || throw(ArgumentError("covariate column :$c not found in data"))
    end

    if method === :discrete_lmtp
        raw_res = if arm_hi !== nothing && arm_ref !== nothing
            eff_levels = levels === nothing ? sort!(unique(collect(skipmissing(df[!, trt])))) : levels
            run_discrete_lmtp_contrast(
                df, trt, out;
                arm_hi = arm_hi,
                arm_ref = arm_ref,
                levels = eff_levels,
                baseline = covs,
                kwargs...,
            )
        elseif policy !== nothing
            run_discrete_lmtp(
                df, trt, out;
                policy = policy,
                baseline = covs,
                kwargs...,
            )
        else
            throw(ArgumentError(
                "execute_path_plan with method=:discrete_lmtp requires either `policy` or `arm_hi`/`arm_ref`",
            ))
        end
        return merge(raw_res, (;
            path_plan_status = plan.status,
            cert_status = CausalDynamics.certificate_status(plan.cert),
            recoverability_assumed = plan.recoverability_assumed,
            allow_conditional = plan.allow_conditional,
        ))
    else
        policy_kw = policy === nothing ? NamedTuple() : (; policy = policy)
        return run_lmtp_grid(
            df, trt, out;
            baseline = covs,
            policy_kw...,
            kwargs...,
        )
    end
end
