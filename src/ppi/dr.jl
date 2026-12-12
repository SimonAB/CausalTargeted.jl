"""
    run_dr_longitudinal_ppi(df, spec; conditional_means,
                            method=:va_ppi_f, level=0.95, correction=:none)

Experimental DR-VA-PPI for a [`LongitudinalLinearModel`](@ref) with singleton
visits. Supply `conditional_means` as one column name per visit, containing
external estimates of the expected outcome given the common information
available before recording. Structural positions use the actual outcome.
The design must be measurable given that information. Predictions in
`spec` remain separate. Both rules are treated as trained externally.

Under sequential MAR, positivity and the regularity conditions of
[Li, Chen & Wu (2026), Theorem 2 and Supplement §S3.9](https://arxiv.org/html/2612.15781v1),
a correct observation model suffices. With misspecified observation
probabilities the conditional means must be correct, the true and working
probabilities must depend only on that same information, and the masked
prediction score must be conditionally centred at its population root (S21).
Marginal predictive accuracy does not establish these conditions.

The result retains the original WOV estimate in `wov`. See
`diagnostics.corrected_base` and `diagnostics.correction_roots` for S18–S20.
Do not supply conditional means fitted on these same subjects, since their
estimation uncertainty would then enter the influence function.
"""
function run_dr_longitudinal_ppi(df::AbstractDataFrame, spec::LongitudinalPPISpec;
        conditional_means::AbstractVector{Symbol}, method::Symbol = :va_ppi_f,
        level::Real = 0.95, correction::Symbol = :none)
    spec.target isa LongitudinalLinearModel && all(g -> length(g) == 1, spec.visit_sets) ||
        throw(ArgumentError("DR requires a linear model with singleton visits"))
    method in (:va_ppi_f, :va_ppi_m) || throw(ArgumentError("choose :va_ppi_f or :va_ppi_m"))
    T = length(spec.outcomes)
    length(conditional_means) == T || throw(ArgumentError("supply a conditional mean per visit"))
    fit = _ppi_roots(df, spec, method, correction)
    isempty(fit.refs) && throw(ArgumentError("DR requires at least one non-structural visit"))

    # For linear scores E[D(Y-D'ζ)|G] = D(E[Y|G]-D'ζ). With singleton
    # visits the observed and filtered roots for this pseudo-outcome are
    # precisely S18 and S19. The filtered root uses every subject even though
    # their actual outcome may be missing. Structural visits enter unchanged.
    aux = DataFrame(df; copycols=false)
    cols = Symbol[]
    for t in 1:T
        src = t in spec.structurally_observed ? spec.outcomes[t] : conditional_means[t]
        t in spec.structurally_observed || !(src in spec.outcomes) ||
            throw(ArgumentError("a response cannot supply its own conditional mean"))
        col = gensym(:conditional_mean)
        aux[!, col] = df[!, src]
        push!(cols, col)
    end
    qspec = LongitudinalPPISpec(; spec.outcomes, predictions=cols, spec.observation,
                                spec.times, spec.structurally_observed, spec.target,
                                spec.provenance)
    q = only(_ppi_roots(aux, qspec, :va_ppi_f, correction).refs)
    # Each term already includes its own derivative through the fitted
    # observation model. Combine subject rows *before* estimating W (S20).
    base = (estimate = fit.base.estimate - q.observed.estimate + q.reference.estimate,
            ic = fit.base.ic - q.observed.ic + q.reference.ic)
    diagnostics = merge(fit.diagnostics, (; corrected_base = base.estimate,
        conditional_means = copy(conditional_means),
        correction_roots = (observed=q.observed.estimate, full=q.reference.estimate)))
    label = method === :va_ppi_f ? :dr_va_ppi_f : :dr_va_ppi_m
    return _ppi_finish(spec, label, base, fit.refs, diagnostics;
                       level, correction, wov=fit.base.estimate)
end
