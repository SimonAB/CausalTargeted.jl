# SPDX-License-Identifier: MIT
include("types.jl")
include("observation.jl")
include("roots.jl")

const _PPIRoot = @NamedTuple{estimate::Vector{Float64}, ic::Matrix{Float64}}
const _PPIRef = @NamedTuple{observed::_PPIRoot, reference::_PPIRoot, mask::Vector{BitVector}}

function _ppi_roots(df, spec, method, correction; case_weights = ones(nrow(df)))
    method in (:wov, :va_ppi_f, :va_ppi_m) || throw(ArgumentError("unknown PPI method"))
    correction in (:none, :df, :md) || throw(ArgumentError("unknown correction"))
    n, T = nrow(df), length(spec.outcomes)
    n >= 2 || throw(ArgumentError("at least two subjects are required"))
    length(case_weights) == n && all(x -> isfinite(x) && x > 0, case_weights) ||
        throw(ArgumentError("invalid case weights"))
    Y = Matrix{Union{Missing,Float64}}(df[:, spec.outcomes])
    all(y -> ismissing(y) || isfinite(y), Y) || throw(ArgumentError("non-finite outcome"))
    R = .!ismissing.(Y)
    sets = spec.visit_sets
    bandwidth = spec.target isa PairwiseSlope ? spec.target.bandwidth : 0.0
    correction === :md && !iszero(bandwidth) &&
        throw(ArgumentError(":md requires a linear estimating equation"))
    P, nuisance = _ppi_observation(df, spec, R, case_weights)
    terms = _ppi_design(df, spec)
    rules = method === :wov ? Vector{BitVector}[] : _ppi_masks(spec)
    isempty(rules) || !isempty(spec.predictions) ||
        throw(ArgumentError("augmentation requires prediction columns"))
    pred = isempty(rules) ? zeros(n,0) : _ppi_columns(df, spec.predictions)
    panel = (; Y, R, P, pred, sets, nuisance, terms, target = spec.target, bandwidth, case_weights)
    observed = [trues(length(g)) for g in sets]
    base, support = _ppi_root(panel, observed, :observed, correction)
    refs = _PPIRef[]
    mask_support = typeof((; observed = support, reference = support))[]
    for rule in rules
        obs, os = _ppi_root(panel, rule, :observed, correction)
        ref, rs = _ppi_root(panel, rule, method, correction)
        push!(refs, (; observed = obs, reference = ref, mask = rule))
        push!(mask_support, (; observed = os, reference = rs))
    end
    diagnostics = (; observation_rates = vec(mean(R; dims = 1)),
                   probability_ranges = map(extrema, eachcol(P)),
                   support, mask_support, provenance = spec.provenance)
    return (; base, refs, diagnostics)
end

"""
    run_longitudinal_ppi(df, spec; method=:va_ppi_f, level=0.95, correction=:none, cluster=nothing)

Estimate a full-data longitudinal target from independent subjects under
sequential missingness at random and positivity. [Li, Chen & Wu (2026),
§§3–4, Theorem 1 and Corollary 1](https://arxiv.org/html/2612.15781v1)
describe the estimating equations and optimal linear augmentation.

- `:wov` weights observed visit sets using realised histories.
- `:va_ppi_f` compares predicted contributions in observed and filtered
  subjects, requiring only the retained outcomes in the latter.
- `:va_ppi_m` uses the exact incomplete pattern as the comparison group.

The [`LongitudinalPPIResult`](@ref) reports joint subject-level inference
including fitted observation-model uncertainty. `:md` uses the
Mancl–DeRouen residual correction for linear targets. `:df` scales the
covariance by the ratio of subjects to residual degrees of freedom.
When `cluster` is supplied, subject influence curves are summed within each
cluster to compute a cluster-robust sandwich covariance.
Check `diagnostics.probability_ranges`, `support` and `mask_support`
before interpreting Wald intervals. Weights are never clipped.
"""
function run_longitudinal_ppi(df::AbstractDataFrame, spec::LongitudinalPPISpec;
        method::Symbol = :va_ppi_f, level::Real = 0.95, correction::Symbol = :none,
        cluster::Union{Nothing, Symbol, AbstractVector} = nothing)
    cluster_ids = if cluster === nothing
        nothing
    elseif cluster isa Symbol
        hasproperty(df, cluster) || throw(ArgumentError("cluster column :$cluster not found in data"))
        col = collect(df[!, cluster])
        any(ismissing, col) && throw(ArgumentError("cluster column :$cluster contains missing values"))
        col
    else
        length(cluster) == nrow(df) || throw(ArgumentError("cluster length ($(length(cluster))) must match nrow(df) ($(nrow(df)))"))
        col = collect(cluster)
        any(ismissing, col) && throw(ArgumentError("cluster contains missing values"))
        col
    end
    fit = _ppi_roots(df, spec, method, correction)
    return _ppi_finish(spec, method, fit.base, fit.refs, fit.diagnostics;
                       level, correction, cluster_ids, cluster_label = cluster)
end
