# SPDX-License-Identifier: MIT

abstract type _PPITarget end
abstract type _PPIObservation end

"""
    VisitMeans()

Estimate each full-data marginal mean jointly. For binary outcomes these
are visit-specific prevalences. No treatment assignment or causal
identification is implicit in this target.
"""
struct VisitMeans <: _PPITarget end

"""
    VisitMeanChange(from, to)

Estimate the marginal mean at visit index `to` minus that at `from`.
Indices are one-based positions in the ordered outcome columns. The
contrast uses the joint fit of [`VisitMeans`](@ref) and its covariance,
so contributors need not have both outcomes recorded.
"""
struct VisitMeanChange <: _PPITarget
    from::Int
    to::Int
end

"""
    VisitPairTransition(from, to)
    VisitPairTransition(pairs)

Estimate joint binary transition probabilities
``\\theta = \\Pr(Y_{is} = 0, Y_{it} = 1) = \\mathbb{E}[(1 - Y_{is}) Y_{it}]``
for one or more ordered visit pairs ``(s, t)`` with ``1 \\le s < t``.
Each pair uses the visit set ``\\{s, t\\}`` with product observation weight
``(R_{is}/p_{is})(R_{it}/p_{it})`` and prediction proxy
``(1 - \\widehat{Y}_{is}) \\widehat{Y}_{it}``. See
[Li, Chen & Wu (2026), §§3–4](https://arxiv.org/html/2612.15781v1).
"""
struct VisitPairTransition <: _PPITarget
    pairs::Vector{Tuple{Int,Int}}
    function VisitPairTransition(pairs::Vector{Tuple{Int,Int}})
        isempty(pairs) && throw(ArgumentError("supply at least one (from, to) visit pair"))
        allunique(pairs) || throw(ArgumentError("visit pairs must be unique"))
        for (s, t) in pairs
            1 <= s < t || throw(ArgumentError("each transition pair requires 1 <= from < to; got ($s, $t)"))
        end
        new(copy(pairs))
    end
end
VisitPairTransition(pairs::AbstractVector{<:Tuple{Integer,Integer}}) =
    VisitPairTransition(Tuple{Int,Int}[(Int(s), Int(t)) for (s, t) in pairs])
VisitPairTransition(from::Integer, to::Integer) =
    VisitPairTransition([(Int(from), Int(to))])

"""
    ConditionalAcquisition(from, to)

Estimate the conditional acquisition probability
``\\psi = \\Pr(Y_{it} = 1 \\mid Y_{is} = 0) = \\mathbb{E}[(1 - Y_{is}) Y_{it}] / \\mathbb{E}[1 - Y_{is}]``
for an ordered visit pair ``1 \\le s < t``. Solved via the stacked
two-component estimating equation for numerator ``\\mathbb{E}[(1 - Y_{is}) Y_{it}]``
on visit set ``\\{s, t\\}`` and denominator ``\\mathbb{E}[1 - Y_{is}]`` on
visit set ``\\{s\\}``, with delta-method influence function
``\\phi_{\\psi, i} = (\\phi_{\\text{num}, i} - \\psi\\,\\phi_{\\text{den}, i}) / \\theta_{\\text{den}}``.
See [Li, Chen & Wu (2026), §§3–4](https://arxiv.org/html/2612.15781v1).
"""
struct ConditionalAcquisition <: _PPITarget
    from::Int
    to::Int
    function ConditionalAcquisition(from::Integer, to::Integer)
        s, t = Int(from), Int(to)
        1 <= s < t || throw(ArgumentError("conditional acquisition requires 1 <= from < to; got ($s, $t)"))
        new(s, t)
    end
end

"""
    LongitudinalLinearModel(designs)

Working-independence linear estimating equation with one vector of numeric
covariate column names per visit. Columns at the same position share a
coefficient across visits. An intercept is added automatically. For instance,
`LongitudinalLinearModel([[:age, :x0], [:age, :x1]])` estimates three
coefficients. See [Li, Chen & Wu (2026), §5.1](https://arxiv.org/html/2612.15781v1).
"""
struct LongitudinalLinearModel <: _PPITarget
    designs::Vector{Vector{Symbol}}
end

"""
    PairwiseSlope(covariates=Symbol[]; bandwidth=0.75)

Fit a Gaussian-kernel smoothed median regression to all within-subject
slopes using subject-level covariates and an automatic intercept.
`bandwidth` is in outcome units per unit of model time. The default
reproduces [Li, Chen & Wu (2026), Supplement §S5.3, eq. S32](https://arxiv.org/html/2612.15781v1).
Specify the actual visit times in [`LongitudinalPPISpec`](@ref).
"""
struct PairwiseSlope <: _PPITarget
    covariates::Vector{Symbol}
    bandwidth::Float64
    function PairwiseSlope(covariates = Symbol[]; bandwidth = 0.75)
        isfinite(bandwidth) && bandwidth > 0 ||
            throw(ArgumentError("bandwidth must be positive and finite"))
        new(collect(Symbol, covariates), Float64(bandwidth))
    end
end

"""
    KnownObservation(probabilities)

Supply known observation probabilities along the realised histories, as
ordered numeric column names or a subject-by-visit matrix. Structural visits
have probability one. For estimated probabilities use [`LogisticObservation`](@ref)
so the influence function includes estimation uncertainty.
"""
struct KnownObservation{P<:Union{Vector{Symbol}, Matrix{Float64}}} <: _PPIObservation
    probabilities::P
end
KnownObservation(p::AbstractMatrix{<:Real}) = KnownObservation(Matrix{Float64}(p))
KnownObservation(p::AbstractVector{Symbol}) = KnownObservation(collect(p))

"""
    LogisticObservation(histories)

Fit a separate logistic observation model at each non-structural visit.
Supply one vector of fully observed numeric column names per visit.
An intercept is automatic and `Symbol[]` gives an intercept-only design.
Encode previous response indicators and observed-history summaries before
fitting. Features must be available before the current response is determined.
Entries at structural visits are ignored.
"""
struct LogisticObservation <: _PPIObservation
    histories::Vector{Vector{Symbol}}
end

"""
    LongitudinalPPISpec(; outcomes, observation, predictions=Symbol[],
        structurally_observed=Int[], times=0:length(outcomes)-1,
        target=VisitMeans(), visit_sets=:auto, masks=:all, provenance=:external)

Define a full-data target and observation model for a wide table with one
independent subject per row. Use `missing` for unrecorded outcomes.
`structurally_observed` contains **one-based positions** guaranteed observed
by design. `times` gives the corresponding model times.

`:auto` uses singleton visits for means and linear regression, and
`:pairwise` for slopes. `:trajectory` requires complete trajectories.
Explicit sets of increasing visit indices must assign each estimating
term to exactly one covering set.

`masks=:all` enumerates admissible rules (up to eight optional visits
per set). For longer series or sparse patterns, prespecify `:minimal`
to retain only structural visits or supply candidate bit vectors, e.g.
`masks=[[1,0], [0,1]]` for pairwise sets. A one retains an outcome.
Each candidate applies wherever admissible. The WOV fit skips masks.

Supply one prediction column per visit for augmentation. Predictions must
be available for all subjects, including those with recorded outcomes.
Use `:external` for independently trained rules or `:synthetic` for
simulations. Verify that the same prediction is admissible under every mask
as in [Li, Chen & Wu (2026), Assumption 2](https://arxiv.org/html/2612.15781v1).
The software cannot detect leakage through precomputed columns.
"""
struct LongitudinalPPISpec{T<:_PPITarget,O<:_PPIObservation}
    outcomes::Vector{Symbol}
    predictions::Vector{Symbol}
    structurally_observed::Vector{Int}
    times::Vector{Float64}
    target::T
    visit_sets::Vector{Vector{Int}}
    masks::Union{Symbol,Vector{BitVector}}
    observation::O
    provenance::Symbol
end

function LongitudinalPPISpec(; outcomes, observation::_PPIObservation, predictions = Symbol[],
        structurally_observed = Int[], times = 0:(length(outcomes)-1),
        target::_PPITarget = VisitMeans(), visit_sets = :auto, masks = :all,
        provenance = :external)
    y, pred = collect(Symbol, outcomes), collect(Symbol, predictions)
    t, structural = collect(Float64, times), collect(Int, structurally_observed)
    T = length(y)
    T > 0 && allunique(y) || throw(ArgumentError("outcomes must be nonempty and unique"))
    (isempty(pred) || length(pred) == T) && isdisjoint(y, pred) ||
        throw(ArgumentError("supply separate prediction columns aligned to every outcome"))
    length(t) == T && all(isfinite, t) && all(>(0), diff(t)) ||
        throw(ArgumentError("provide one strictly increasing finite time per visit"))
    allunique(structural) && all(j -> 1 <= j <= T, structural) ||
        throw(ArgumentError("invalid structural visit indices"))
    provenance in (:external, :synthetic) ||
        throw(ArgumentError("only external or synthetic predictions are supported"))
    if target isa VisitMeanChange
        1 <= target.from <= T && 1 <= target.to <= T && target.from != target.to ||
            throw(ArgumentError("change requires two distinct visit indices"))
    elseif target isa VisitPairTransition
        all(pair -> 1 <= pair[1] < pair[2] <= T, target.pairs) ||
            throw(ArgumentError("transition pair indices must satisfy 1 <= from < to <= $T"))
    elseif target isa ConditionalAcquisition
        1 <= target.from < target.to <= T ||
            throw(ArgumentError("conditional acquisition requires 1 <= from < to <= $T"))
    elseif target isa LongitudinalLinearModel
        length(target.designs) == T && allequal(length.(target.designs)) ||
            throw(ArgumentError("provide one equally sized design per visit"))
    elseif target isa PairwiseSlope
        T >= 2 || throw(ArgumentError("a slope requires at least two visits"))
    end
    if observation isa LogisticObservation
        length(observation.histories) == T ||
            throw(ArgumentError("provide one observation history per visit"))
    end
    sets = _ppi_sets(target, T, visit_sets)
    if masks isa Symbol
        masks in (:all, :minimal) || throw(ArgumentError("invalid mask selection"))
    else
        isempty(masks) && throw(ArgumentError("supply at least one candidate mask"))
        masks = unique(BitVector[BitVector(m) for m in masks])
    end
    return LongitudinalPPISpec(y, pred, structural, t, target, sets, masks, observation, provenance)
end

_ppi_terms(::PairwiseSlope, T) = [[a,b] for a in 1:T for b in (a+1):T]
_ppi_terms(target::VisitPairTransition, T) = [[s, t] for (s, t) in target.pairs]
_ppi_terms(target::ConditionalAcquisition, T) = [[target.from, target.to], [target.from]]
_ppi_terms(::_PPITarget, T) = [[j] for j in 1:T]

function _ppi_sets(target, T, sets)
    terms = _ppi_terms(target, T)
    sets === :auto && return terms
    sets === :trajectory && return [collect(1:T)]
    if sets isa Symbol
        if (target isa PairwiseSlope || target isa VisitPairTransition) && sets === :pairwise
            return terms
        elseif !(target isa PairwiseSlope || target isa VisitPairTransition || target isa ConditionalAcquisition) && sets === :singleton
            return terms
        end
        throw(ArgumentError("incompatible visit sets for target"))
    end
    groups = [collect(Int, g) for g in sets]
    allunique(groups) || throw(ArgumentError("visit sets must be unique"))
    for group in groups
        issorted(group) && allunique(group) && all(j -> 1 <= j <= T, group) &&
            any(term -> issubset(term, group), terms) ||
            throw(ArgumentError("each visit set must be ordered and cover a target term"))
    end
    if target isa ConditionalAcquisition
        for term in terms
            covering = findall(g -> issubset(term, g), groups)
            !isempty(covering) || throw(ArgumentError("each target term needs a covering visit set"))
            minlen = minimum(length(groups[k]) for k in covering)
            count(k -> length(groups[k]) == minlen, covering) == 1 ||
                throw(ArgumentError("each target term needs a unique minimal covering visit set"))
        end
    else
        all(term -> count(g -> issubset(term, g), groups) == 1, terms) ||
            throw(ArgumentError("each target term needs exactly one covering visit set"))
    end
    return groups
end
