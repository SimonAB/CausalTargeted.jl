# Bridges from CausalTargeted result structs and two-part hurdle outputs to
# CausalDynamics.JointUncertainty for downstream contrast and propagation workflows.

function _ppi_default_labels(fit::LongitudinalPPIResult)
    spec = fit.spec
    target = spec.target
    p = length(fit.estimate)
    if target isa VisitMeans && length(spec.outcomes) == p
        return copy(spec.outcomes)
    elseif target isa VisitMeanChange && p == 1
        return [Symbol(spec.outcomes[target.to], "_minus_", spec.outcomes[target.from])]
    elseif target isa ConditionalAcquisition && p == 1
        return [Symbol("acq_", spec.outcomes[target.from], "_to_", spec.outcomes[target.to])]
    elseif target isa VisitPairTransition && length(target.pairs) == p
        return [Symbol("trans_", spec.outcomes[s], "_to_", spec.outcomes[t]) for (s, t) in target.pairs]
    elseif target isa LongitudinalLinearModel && !isempty(target.designs)
        candidate = [:intercept; target.designs[1]]
        if length(candidate) == p && allunique(candidate)
            return candidate
        end
        return [Symbol("beta_", j) for j in 1:p]
    elseif target isa PairwiseSlope
        candidate = [:intercept; target.covariates]
        if length(candidate) == p && allunique(candidate)
            return candidate
        end
        return [Symbol("slope_beta_", j) for j in 1:p]
    end
    return [Symbol("param_", j) for j in 1:p]
end

"""
    CausalDynamics.joint_uncertainty(fit::LongitudinalPPIResult;
        context=nothing, retain=:covariance, labels=nothing) -> CausalDynamics.JointUncertainty

Convert a [`LongitudinalPPIResult`](@ref) into a `CausalDynamics.JointUncertainty`
object preserving the joint parameter estimates and covariance (or subject-level
influence matrix when `retain = :influence`).

`retain` may be `:covariance` (default, analytical covariance matrix),
`:influence` (retains `fit.ic` rows with `source = :influence`), or `:none`.
"""
function CausalDynamics.joint_uncertainty(
    fit::LongitudinalPPIResult;
    context::Union{Nothing, NamedTuple} = nothing,
    retain::Union{Symbol, Bool} = :covariance,
    labels::Union{Nothing, AbstractVector{Symbol}} = nothing,
)
    retain_mode = if retain isa Bool
        retain ? :influence : :covariance
    elseif retain in (:covariance, :influence, :none)
        retain
    else
        throw(ArgumentError("retain must be :covariance, :influence, :none, or Bool; got :$retain"))
    end
    lbls = labels === nothing ? _ppi_default_labels(fit) : collect(Symbol, labels)
    base_ctx = (; population = :full_data_target, conditioning = :sequential_mar, unit = :subject)
    ctx = context === nothing ? base_ctx : merge(base_ctx, context)

    p = length(fit.estimate)
    est_ok = length(lbls) == p && all(isfinite, fit.estimate)
    cov_ok = size(fit.covariance) == (p, p) && all(isfinite, fit.covariance)
    ic_ok = size(fit.ic, 2) == p && size(fit.ic, 1) >= 2 && all(isfinite, fit.ic)
    diag = (;
        method = fit.method,
        correction = fit.diagnostics.correction,
        level = fit.diagnostics.level,
        rank = fit.diagnostics.rank,
        target = typeof(fit.spec.target),
    )

    if retain_mode === :influence
        if !est_ok || !ic_ok
            return CausalDynamics.joint_uncertainty(
                lbls, fit.estimate;
                kind = :sampling, context = ctx, covariance = nothing,
                status = :unavailable, diagnostics = diag,
            )
        end
        n = size(fit.ic, 1)
        return CausalDynamics.joint_uncertainty(
            lbls, fit.estimate;
            kind = :sampling, context = ctx, source = :influence,
            rows = fit.ic, ids = collect(1:n), retain = true,
            status = :available, diagnostics = diag,
        )
    end

    if !est_ok || !cov_ok
        return CausalDynamics.joint_uncertainty(
            lbls, fit.estimate;
            kind = :sampling, context = ctx, covariance = nothing,
            status = :unavailable, diagnostics = diag,
        )
    end
    Σ = Matrix{Float64}(Symmetric(0.5 .* (fit.covariance .+ fit.covariance')))
    return CausalDynamics.joint_uncertainty(
        lbls, fit.estimate;
        kind = :sampling, context = ctx, covariance = Σ,
        status = :available, diagnostics = diag,
    )
end

function _hurdle_extract_ic(res)
    if hasproperty(res, :ic) && res.ic isa AbstractVector
        return Float64.(res.ic)
    elseif hasproperty(res, :hi) && hasproperty(res, :ref) &&
            hasproperty(res.hi, :ic) && hasproperty(res.ref, :ic) &&
            res.hi.ic isa AbstractVector && res.ref.ic isa AbstractVector &&
            length(res.hi.ic) == length(res.ref.ic)
        return Float64.(res.hi.ic) .- Float64.(res.ref.ic)
    end
    return nothing
end

function _hurdle_part_status(res, se::Float64)
    if hasproperty(res, :inference_status)
        st = Symbol(res.inference_status)
        if st in (:available, :trivial) && !(isfinite(se) && se >= 0.0)
            return :unavailable
        end
        return st
    end
    return (isfinite(se) && se >= 0.0) ? :available : :unavailable
end

"""
    joint_uncertainty_from_hurdle(res_presence, res_intensity;
        label_prefix="", context=NamedTuple()) -> CausalDynamics.JointUncertainty

Combine two-part hurdle results (`res_presence` and `res_intensity`, e.g., from
[`run_two_part_discrete_lmtp_contrast`](@ref), [`run_discrete_lmtp_contrast`](@ref),
or [`bayesian_policy_contrast`](@ref) on a hurdle fit) into a single
`CausalDynamics.JointUncertainty` object.

For frequentist / LMTP hurdle parts:
- When both parts expose aligned influence curves of equal length, cross-covariance
  is estimated via their empirical influence correlation scaled by the reported SEs.
- When `res_intensity` is estimated on the positive-only subsample (so sample sizes
  differ or influence curves are unaligned), the cross-covariance is zero by
  conditional orthogonality of the two-part hurdle score (`Σ = Diagonal([se1^2, se2^2])`).
- Unavailable or non-finite uncertainty propagates into `status !== :available`
  without fabricating a covariance matrix.
"""
function joint_uncertainty_from_hurdle(
    res_presence,
    res_intensity;
    label_prefix::Union{AbstractString, Symbol} = "",
    context::NamedTuple = NamedTuple(),
)
    pfx_str = String(label_prefix)
    pfx = isempty(pfx_str) ? "" : string(pfx_str, "_")
    base_ctx = (; population = :target_cohort, conditioning = :hurdle_two_part, unit = :subject)
    ctx = merge(base_ctx, context)

    # Vector/Bayesian hurdle contrast parts (fields :mean, :covariance)
    if hasproperty(res_presence, :mean) && hasproperty(res_intensity, :mean)
        m1 = length(res_presence.mean)
        m2 = length(res_intensity.mean)
        labels = vcat(
            [Symbol(pfx, "presence_", j) for j in 1:m1],
            [Symbol(pfx, "intensity_", j) for j in 1:m2],
        )
        est = vcat(Float64.(res_presence.mean), Float64.(res_intensity.mean))
        cov_ok = hasproperty(res_presence, :covariance) && hasproperty(res_intensity, :covariance) &&
            size(res_presence.covariance) == (m1, m1) && size(res_intensity.covariance) == (m2, m2) &&
            all(isfinite, res_presence.covariance) && all(isfinite, res_intensity.covariance) &&
            all(isfinite, est)
        diag = (; hurdle = true, covariance_source = :block_diagonal)
        if !cov_ok
            return CausalDynamics.joint_uncertainty(
                labels, est;
                kind = :posterior, context = ctx, covariance = nothing,
                status = :unavailable, diagnostics = diag,
            )
        end
        Σ = zeros(Float64, m1 + m2, m1 + m2)
        Σ[1:m1, 1:m1] .= 0.5 .* (res_presence.covariance .+ res_presence.covariance')
        Σ[(m1 + 1):(m1 + m2), (m1 + 1):(m1 + m2)] .= 0.5 .* (res_intensity.covariance .+ res_intensity.covariance')
        return CausalDynamics.joint_uncertainty(
            labels, est;
            kind = :posterior, context = ctx, covariance = Σ,
            status = :available, diagnostics = diag,
        )
    end

    hasproperty(res_presence, :estimate) && hasproperty(res_intensity, :estimate) ||
        throw(ArgumentError("res_presence and res_intensity must expose :estimate (or :mean)"))

    labels = [Symbol(pfx, "presence"), Symbol(pfx, "intensity")]
    est1 = Float64(res_presence.estimate)
    est2 = Float64(res_intensity.estimate)
    se1 = hasproperty(res_presence, :se) ? Float64(res_presence.se) : NaN
    se2 = hasproperty(res_intensity, :se) ? Float64(res_intensity.se) : NaN
    st1 = _hurdle_part_status(res_presence, se1)
    st2 = _hurdle_part_status(res_intensity, se2)
    ok1 = st1 in (:available, :trivial) && isfinite(est1) && isfinite(se1) && se1 >= 0.0
    ok2 = st2 in (:available, :trivial) && isfinite(est2) && isfinite(se2) && se2 >= 0.0

    if !ok1 || !ok2
        status = !ok1 ? (st1 in (:available, :trivial) ? :unavailable : st1) :
            (st2 in (:available, :trivial) ? :unavailable : st2)
        diag = (; presence_status = st1, intensity_status = st2, hurdle = true)
        return CausalDynamics.joint_uncertainty(
            labels, [est1, est2];
            kind = :sampling, context = ctx, covariance = nothing,
            status = status, diagnostics = diag,
        )
    end

    ic1 = _hurdle_extract_ic(res_presence)
    ic2 = _hurdle_extract_ic(res_intensity)
    cov12 = 0.0
    cov_source = :conditional_orthogonal
    if ic1 !== nothing && ic2 !== nothing &&
            length(ic1) == length(ic2) && length(ic1) >= 2 &&
            all(isfinite, ic1) && all(isfinite, ic2)
        n1 = norm(ic1)
        n2 = norm(ic2)
        if n1 > 0.0 && n2 > 0.0 && se1 > 0.0 && se2 > 0.0
            ρ = clamp(dot(ic1, ic2) / (n1 * n2), -1.0, 1.0)
            cov12 = ρ * se1 * se2
            cov_source = :aligned_ic
        end
    end
    Σ = [se1 * se1  cov12; cov12  se2 * se2]
    diag = (;
        presence_status = st1,
        intensity_status = st2,
        covariance_source = cov_source,
        hurdle = true,
    )
    return CausalDynamics.joint_uncertainty(
        labels, [est1, est2];
        kind = :sampling, context = ctx, covariance = Σ,
        status = :available, diagnostics = diag,
    )
end

"""
    CausalDynamics.joint_uncertainty(res::MixedGComputationResult;
        context=nothing, labels=nothing) -> CausalDynamics.JointUncertainty

Convert a [`MixedGComputationResult`](@ref) trajectory contrast into a
`CausalDynamics.JointUncertainty` object using `res.effect` and `res.vcov`.
"""
function CausalDynamics.joint_uncertainty(
    res::MixedGComputationResult;
    context::Union{Nothing, NamedTuple} = nothing,
    labels::Union{Nothing, AbstractVector{Symbol}} = nothing,
)
    T = length(res.effect)
    lbls = if labels !== nothing
        collect(Symbol, labels)
    else
        cand = [Symbol(res.outcome, "_t", replace(string(t), "." => "_")) for t in res.times]
        length(cand) == T && allunique(cand) ? cand : [Symbol("effect_", j) for j in 1:T]
    end
    base_ctx = (; population = :target_cohort, conditioning = :parametric_mixed_gcomp, unit = res.id)
    ctx = context === nothing ? base_ctx : merge(base_ctx, context)
    diag = (;
        treatment = res.treatment,
        outcome = res.outcome,
        random_effects = res.random_effects,
        uncertainty = res.uncertainty,
    )
    est_ok = length(lbls) == T && all(isfinite, res.effect)
    cov_ok = res.vcov !== nothing && size(res.vcov) == (T, T) && all(isfinite, res.vcov)
    if !est_ok || !cov_ok
        return CausalDynamics.joint_uncertainty(
            lbls, res.effect;
            kind = :sampling, context = ctx, covariance = nothing,
            status = :unknown_covariance, diagnostics = diag,
        )
    end
    Σ = Matrix{Float64}(Symmetric(0.5 .* (res.vcov .+ res.vcov')))
    return CausalDynamics.joint_uncertainty(
        lbls, res.effect;
        kind = :sampling, context = ctx, covariance = Σ,
        status = :available, diagnostics = diag,
    )
end

"""
    CausalDynamics.joint_uncertainty(res::MMRMResult;
        context=nothing, labels=nothing) -> CausalDynamics.JointUncertainty

Convert an [`MMRMResult`](@ref) into a `CausalDynamics.JointUncertainty` object
by delegating to `res.contrast`.
"""
function CausalDynamics.joint_uncertainty(
    res::MMRMResult;
    context::Union{Nothing, NamedTuple} = nothing,
    labels::Union{Nothing, AbstractVector{Symbol}} = nothing,
)
    return CausalDynamics.joint_uncertainty(res.contrast; context, labels)
end
