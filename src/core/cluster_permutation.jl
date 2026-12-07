"""Blocked cluster-summary and exact/Monte Carlo permutation inference."""

"""
    ClusterPermutationResult

Result of [`cluster_permutation_contrast`](@ref): cluster-summary contrast
estimate, two-sided permutation `p_value`, small-sample `t`-based cluster-summary
interval (`se`, `lower`, `upper`, `df`, `t_stat`, `t_p_value`), permutation
details (`method`, `n_permutations`, `n_clusters_hi`, `n_clusters_ref`,
`n_blocks`), cluster-level summary table (`cluster_summaries`), permutation
null distribution (`null_distribution`), and full `metadata`.
"""
struct ClusterPermutationResult
    estimate::Float64
    p_value::Float64
    se::Float64
    lower::Float64
    upper::Float64
    df::Float64
    t_stat::Float64
    t_p_value::Float64
    method::Symbol
    n_permutations::Int
    n_clusters_hi::Int
    n_clusters_ref::Int
    n_blocks::Int
    cluster_summaries::DataFrame
    null_distribution::Vector{Float64}
    metadata::NamedTuple
end

function Base.show(io::IO, res::ClusterPermutationResult)
    print(
        io,
        "ClusterPermutationResult(estimate=",
        round(res.estimate; digits = 4),
        ", p=",
        round(res.p_value; digits = 4),
        ", method=:",
        res.method,
        ", n_perm=",
        res.n_permutations,
        ", ci=[",
        round(res.lower; digits = 4),
        ", ",
        round(res.upper; digits = 4),
        "])",
    )
end

function _validate_cluster_perm_outcome(col, family::Symbol)
    n = length(col)
    y = Vector{Float64}(undef, n)
    if family === :gaussian
        @inbounds for i in 1:n
            v = col[i]
            (v isa Real && isfinite(v)) || throw(ArgumentError(
                "gaussian outcome must contain finite real values",
            ))
            y[i] = Float64(v)
        end
    elseif family === :binomial
        @inbounds for i in 1:n
            v = col[i]
            if v isa Bool
                y[i] = v ? 1.0 : 0.0
            elseif v isa Real && isfinite(v) && (v == 0 || v == 1)
                y[i] = Float64(v)
            else
                throw(ArgumentError(
                    "binomial outcome must contain binary 0/1 (or Bool) values",
                ))
            end
        end
    elseif family === :poisson
        @inbounds for i in 1:n
            v = col[i]
            (v isa Real && isfinite(v) && v >= 0) || throw(ArgumentError(
                "poisson outcome must contain finite non-negative values",
            ))
            y[i] = Float64(v)
        end
    else
        throw(ArgumentError(
            "family must be :gaussian, :binomial, or :poisson; got :$family",
        ))
    end
    return y
end

function _fit_cluster_perm_covariate_residuals(
    sub::DataFrame,
    y::Vector{Float64},
    covs::Vector{Symbol},
    block::Union{Nothing, Symbol},
    family::Symbol,
)
    n = nrow(sub)
    reg_df = DataFrame()
    for c in covs
        if block !== nothing && c === block && Base.nonmissingtype(eltype(sub[!, c])) <: Real
            reg_df[!, c] = string.(sub[!, c])
        else
            reg_df[!, c] = sub[!, c]
        end
    end
    reg_cols = copy(covs)
    if block !== nothing && !(block in covs)
        reg_df[!, block] = string.(sub[!, block])
        push!(reg_cols, block)
    end

    schema = fit_covariate_schema(reg_df, reg_cols)
    X = design_matrix(schema, reg_df)
    μ_hat = if family === :gaussian
        coef = _fit_weighted_gaussian_glm(X, y, ones(Float64, n))
        X * coef
    elseif family === :binomial
        try
            m = GLM.glm(X, y, Binomial(), LogitLink(); dropcollinear = true)
            Float64.(GLM.predict(m))
        catch
            coef = _fit_weighted_binomial_glm(X, y, ones(Float64, n))
            _predict_canonical_glm(X, coef, :binomial)
        end
    else
        try
            m = GLM.glm(X, y, Poisson(), LogLink(); dropcollinear = true)
            Float64.(GLM.predict(m))
        catch
            coef = _fit_weighted_poisson_glm(X, y, ones(Float64, n))
            _predict_canonical_glm(X, coef, :poisson)
        end
    end
    return y .- μ_hat
end

# Knuth's Algorithm L for lexicographically next distinct multiset permutation.
function _next_multiset_permutation!(a::Vector{Int})
    n = length(a)
    n <= 1 && return false
    i = n - 1
    @inbounds while i >= 1 && a[i] >= a[i + 1]
        i -= 1
    end
    i < 1 && return false
    j = n
    @inbounds while a[j] <= a[i]
        j -= 1
    end
    @inbounds a[i], a[j] = a[j], a[i]
    lo = i + 1
    hi = n
    @inbounds while lo < hi
        a[lo], a[hi] = a[hi], a[lo]
        lo += 1
        hi -= 1
    end
    return true
end

function _multiset_perm_count(arms::Vector{Int})::BigInt
    n = length(arms)
    n0 = count(==(0), arms)
    n1 = count(==(1), arms)
    n2 = count(==(2), arms)
    return factorial(BigInt(n)) ÷ (factorial(BigInt(n0)) * factorial(BigInt(n1)) * factorial(BigInt(n2)))
end

function _eval_cluster_contrast(
    block_arms::Vector{Vector{Int}},
    block_summaries::Vector{Vector{Float64}},
    block_counts_hi::Vector{Int},
    block_counts_ref::Vector{Int},
    paired_blocks::Bool,
)
    B_blk = length(block_arms)
    if paired_blocks
        total = 0.0
        @inbounds for b in 1:B_blk
            arms_b = block_arms[b]
            sums_b = block_summaries[b]
            s_hi = 0.0
            s_ref = 0.0
            for k in eachindex(arms_b)
                a = arms_b[k]
                if a == 1
                    s_hi += sums_b[k]
                elseif a == 2
                    s_ref += sums_b[k]
                end
            end
            total += s_hi / block_counts_hi[b] - s_ref / block_counts_ref[b]
        end
        return total / B_blk
    end

    s_hi = 0.0
    n_hi = 0
    s_ref = 0.0
    n_ref = 0
    @inbounds for b in 1:B_blk
        arms_b = block_arms[b]
        sums_b = block_summaries[b]
        for k in eachindex(arms_b)
            a = arms_b[k]
            if a == 1
                s_hi += sums_b[k]
                n_hi += 1
            elseif a == 2
                s_ref += sums_b[k]
                n_ref += 1
            end
        end
    end
    return s_hi / n_hi - s_ref / n_ref
end

function _enumerate_exact_permutations!(
    null_dist::Vector{Float64},
    block_arms::Vector{Vector{Int}},
    block_summaries::Vector{Vector{Float64}},
    block_counts_hi::Vector{Int},
    block_counts_ref::Vector{Int},
    paired_blocks::Bool,
)
    B_blk = length(block_arms)
    idx = Ref(0)
    function recurse(b::Int)
        if b > B_blk
            idx[] += 1
            null_dist[idx[]] = _eval_cluster_contrast(
                block_arms, block_summaries, block_counts_hi, block_counts_ref, paired_blocks,
            )
            return
        end
        sort!(block_arms[b])
        while true
            recurse(b + 1)
            _next_multiset_permutation!(block_arms[b]) || break
        end
    end
    recurse(1)
    return idx[]
end

function _cluster_summary_t_ci(
    block_arms::Vector{Vector{Int}},
    block_summaries::Vector{Vector{Float64}},
    block_counts_hi::Vector{Int},
    block_counts_ref::Vector{Int},
    paired_blocks::Bool,
    estimate::Float64,
    alpha::Float64,
)
    B_blk = length(block_arms)
    if paired_blocks && B_blk >= 2
        d = Vector{Float64}(undef, B_blk)
        @inbounds for b in 1:B_blk
            arms_b = block_arms[b]
            sums_b = block_summaries[b]
            s_hi = 0.0
            s_ref = 0.0
            for k in eachindex(arms_b)
                a = arms_b[k]
                if a == 1
                    s_hi += sums_b[k]
                elseif a == 2
                    s_ref += sums_b[k]
                end
            end
            d[b] = s_hi / block_counts_hi[b] - s_ref / block_counts_ref[b]
        end
        df = Float64(B_blk - 1)
        se = std(d) / sqrt(B_blk)
        ci_method = :blocked_paired_t
    else
        s_hi = Float64[]
        s_ref = Float64[]
        for b in 1:B_blk
            arms_b = block_arms[b]
            sums_b = block_summaries[b]
            for k in eachindex(arms_b)
                a = arms_b[k]
                if a == 1
                    push!(s_hi, sums_b[k])
                elseif a == 2
                    push!(s_ref, sums_b[k])
                end
            end
        end
        n_hi = length(s_hi)
        n_ref = length(s_ref)
        if n_hi < 2 || n_ref < 2
            return (; se = NaN, lower = NaN, upper = NaN, df = 0.0,
                t_stat = NaN, t_p_value = NaN, ci_method = :unavailable)
        end
        df = Float64(n_hi + n_ref - 2)
        s2_p = ((n_hi - 1) * var(s_hi) + (n_ref - 1) * var(s_ref)) / df
        se = sqrt(max(0.0, s2_p) * (1.0 / n_hi + 1.0 / n_ref))
        ci_method = :pooled_cluster_t
    end

    t_dist = Distributions.TDist(df)
    t_crit = Distributions.quantile(t_dist, 1.0 - alpha / 2.0)
    t_stat = se > 0.0 ? estimate / se : (estimate == 0.0 ? 0.0 : sign(estimate) * Inf)
    t_p_value = se > 0.0 ? 2.0 * Distributions.ccdf(t_dist, abs(t_stat)) :
        (estimate == 0.0 ? 1.0 : 0.0)
    lower = estimate - t_crit * se
    upper = estimate + t_crit * se
    return (; se, lower, upper, df, t_stat, t_p_value, ci_method)
end

"""
    cluster_permutation_contrast(df, trt, outcome; arm_hi, arm_ref, cluster,
        block=nothing, covariates=Symbol[], family=:gaussian,
        handle_missing=:drop, n_perm=nothing, exact_limit=10_000,
        alpha=0.05, rng=Random.default_rng()) -> ClusterPermutationResult

Finite-sample cluster-level randomization/permutation inference for blocked or
unblocked cluster-randomised comparisons between `arm_hi` and `arm_ref`.

When `covariates` is empty, cluster summaries are raw cluster means. When
`covariates` is non-empty, an individual-level regression (`:gaussian`,
`:binomial`, or `:poisson`) on `covariates` (plus `block` fixed effects if
provided) without `trt` is fitted first, and individual residuals `y - μ̂` are
averaged within each cluster.

Every cluster must have a unique treatment arm and (when `block !== nothing`) a
unique block, and both `arm_hi` and `arm_ref` must appear in the data. When
`block !== nothing` and every block contains both `arm_hi` and `arm_ref`, the
test statistic is the average within-block difference of cluster-summary means;
otherwise it is the difference of overall cluster-summary means.

Uses exact enumeration over all valid cluster-arm allocations when total
distinct permutations `<= exact_limit` and `n_perm === nothing`, and Monte Carlo
draws (`n_perm`, default `2000`) otherwise. Also reports a small-sample `t`-based
cluster-summary confidence interval (`df = n_blocks - 1` for blocked paired
contrasts; `df = G - 2` pooled `t` for unblocked contrasts, where
`G = n_clusters_hi + n_clusters_ref`).
"""
function cluster_permutation_contrast(
    df::AbstractDataFrame,
    trt::Symbol,
    outcome::Symbol;
    arm_hi,
    arm_ref,
    cluster::Symbol,
    block::Union{Nothing, Symbol} = nothing,
    covariates::AbstractVector{Symbol} = Symbol[],
    family::Symbol = :gaussian,
    handle_missing::Symbol = :drop,
    permutation_scope::Symbol = :global,
    n_perm::Union{Nothing, Int} = nothing,
    exact_limit::Int = 10_000,
    alpha::Real = 0.05,
    rng::AbstractRNG = Random.default_rng(),
)
    family in (:gaussian, :binomial, :poisson) || throw(ArgumentError(
        "family must be :gaussian, :binomial, or :poisson; got :$family",
    ))
    handle_missing in (:drop, :error) || throw(ArgumentError(
        "handle_missing must be :drop or :error; got :$handle_missing",
    ))
    permutation_scope in (:global, :pairwise) || throw(ArgumentError(
        "permutation_scope must be :global or :pairwise; got :$permutation_scope",
    ))
    (isfinite(alpha) && 0 < alpha < 1) || throw(ArgumentError(
        "alpha must lie strictly between 0 and 1",
    ))
    exact_limit >= 1 || throw(ArgumentError("exact_limit must be at least 1"))
    n_perm === nothing || n_perm >= 1 || throw(ArgumentError("n_perm must be at least 1"))
    arm_hi == arm_ref && throw(ArgumentError("arm_hi and arm_ref must be distinct"))

    covs = collect(Symbol, covariates)
    length(unique(covs)) == length(covs) || throw(ArgumentError("covariates must be unique"))
    trt ∉ covs || throw(ArgumentError("trt must not appear in covariates"))
    outcome ∉ [trt; covs; cluster] || throw(ArgumentError(
        "outcome must be distinct from trt, cluster, and covariates",
    ))
    cluster != trt || throw(ArgumentError("cluster and trt must be distinct"))
    if block !== nothing
        block != trt && block != outcome && block != cluster || throw(ArgumentError(
            "block must be distinct from trt, outcome, and cluster",
        ))
    end

    req_cols = block === nothing ? unique(vcat([trt, outcome, cluster], covs)) :
        unique(vcat([trt, outcome, cluster, block], covs))
    _validate_requested_columns(df, req_cols)
    nrow(df) > 0 || throw(ArgumentError("input DataFrame must not be empty"))

    any(ismissing, df[!, cluster]) && throw(ArgumentError(
        "cluster column :$cluster must not contain missing values",
    ))
    any(ismissing, df[!, trt]) && throw(ArgumentError(
        "treatment column :$trt must not contain missing values",
    ))
    if block !== nothing
        any(ismissing, df[!, block]) && throw(ArgumentError(
            "block column :$block must not contain missing values",
        ))
    end

    drop_cols = unique(vcat([outcome], covs))
    sub = if handle_missing === :drop
        dropmissing(df, drop_cols)
    else
        for col in drop_cols
            any(ismissing, df[!, col]) && throw(ArgumentError(
                "column :$col contains missing values; pass handle_missing=:drop to drop incomplete rows",
            ))
        end
        df
    end
    nrow(sub) > 0 || throw(ArgumentError("no complete rows remain after missingness handling"))
    sub_df = sub isa DataFrame ? sub : DataFrame(sub)

    y = _validate_cluster_perm_outcome(sub_df[!, outcome], family)
    unit_val = isempty(covs) ? y :
        _fit_cluster_perm_covariate_residuals(sub_df, y, covs, block, family)

    # Group rows by cluster and validate cluster-level arm & block uniqueness
    cids = sub_df[!, cluster]
    trts = sub_df[!, trt]
    blks = block === nothing ? nothing : sub_df[!, block]
    cluster_levels = Any[]
    cluster_map = Dict{Any, Int}()
    cluster_rows = Vector{Vector{Int}}()
    for i in 1:nrow(sub_df)
        cid = cids[i]
        g = get!(cluster_map, cid) do
            push!(cluster_levels, cid)
            push!(cluster_rows, Int[])
            length(cluster_levels)
        end
        push!(cluster_rows[g], i)
    end

    G = length(cluster_levels)
    cluster_arms_raw = Vector{Any}(undef, G)
    cluster_arm_codes = Vector{Int}(undef, G)
    cluster_blocks = Vector{Any}(undef, G)
    cluster_sums = Vector{Float64}(undef, G)
    cluster_n = Vector{Int}(undef, G)

    for g in 1:G
        rows = cluster_rows[g]
        arm0 = trts[rows[1]]
        for r in rows
            trts[r] == arm0 || throw(ArgumentError(
                "cluster $(repr(cluster_levels[g])) spans multiple treatment arms",
            ))
        end
        if blks !== nothing
            blk0 = blks[rows[1]]
            for r in rows
                blks[r] == blk0 || throw(ArgumentError(
                    "cluster $(repr(cluster_levels[g])) spans multiple blocks",
                ))
            end
            cluster_blocks[g] = blk0
        else
            cluster_blocks[g] = :_all
        end
        cluster_arms_raw[g] = arm0
        cluster_arm_codes[g] = arm0 == arm_hi ? 1 : (arm0 == arm_ref ? 2 : 0)
        cluster_n[g] = length(rows)
        s = 0.0
        @inbounds for r in rows
            s += unit_val[r]
        end
        cluster_sums[g] = s / length(rows)
    end

    n_clusters_hi = count(==(1), cluster_arm_codes)
    n_clusters_ref = count(==(2), cluster_arm_codes)
    n_clusters_hi >= 1 || throw(ArgumentError("arm_hi=$(repr(arm_hi)) does not appear in the data"))
    n_clusters_ref >= 1 || throw(ArgumentError("arm_ref=$(repr(arm_ref)) does not appear in the data"))

    # Group clusters by block
    block_levels = Any[]
    block_map = Dict{Any, Int}()
    block_cluster_idx = Vector{Vector{Int}}()
    for g in 1:G
        bval = cluster_blocks[g]
        b = get!(block_map, bval) do
            push!(block_levels, bval)
            push!(block_cluster_idx, Int[])
            length(block_levels)
        end
        push!(block_cluster_idx[b], g)
    end

    B_blk = length(block_levels)
    n_blocks = block === nothing ? 0 : B_blk
    block_arms = [cluster_arm_codes[idxs] for idxs in block_cluster_idx]
    block_summaries = [cluster_sums[idxs] for idxs in block_cluster_idx]
    if permutation_scope === :pairwise
        perm_block_arms = Vector{Vector{Int}}(undef, B_blk)
        perm_block_summaries = Vector{Vector{Float64}}(undef, B_blk)
        for b in 1:B_blk
            keep = findall(c -> c == 1 || c == 2, block_arms[b])
            perm_block_arms[b] = block_arms[b][keep]
            perm_block_summaries[b] = block_summaries[b][keep]
        end
    else
        perm_block_arms = block_arms
        perm_block_summaries = block_summaries
    end
    block_counts_hi = [count(==(1), arms_b) for arms_b in perm_block_arms]
    block_counts_ref = [count(==(2), arms_b) for arms_b in perm_block_arms]
    paired_blocks = block !== nothing && all(b -> block_counts_hi[b] >= 1 && block_counts_ref[b] >= 1, 1:B_blk)

    estimate = _eval_cluster_contrast(
        perm_block_arms, perm_block_summaries, block_counts_hi, block_counts_ref, paired_blocks,
    )

    total_perms_big = prod(_multiset_perm_count(arms_b) for arms_b in perm_block_arms)
    use_exact = (n_perm === nothing) && (total_perms_big <= BigInt(exact_limit))
    method = use_exact ? :exact : :monte_carlo
    B_perm = use_exact ? Int(total_perms_big) : (n_perm === nothing ? 2000 : n_perm)
    symmetric_two_arm = all(b -> block_counts_hi[b] == block_counts_ref[b], 1:B_blk)
    min_attainable_p_value = if use_exact
        symmetric_two_arm ? min(1.0, 2.0 / Float64(total_perms_big)) : 1.0 / Float64(total_perms_big)
    else
        1.0 / (1.0 + B_perm)
    end

    null_distribution = Vector{Float64}(undef, B_perm)
    work_arms = [copy(arms_b) for arms_b in perm_block_arms]
    if use_exact
        _enumerate_exact_permutations!(
            null_distribution, work_arms, perm_block_summaries,
            block_counts_hi, block_counts_ref, paired_blocks,
        )
        extreme = count(t -> abs(t) >= abs(estimate) - 1e-12, null_distribution)
        p_value = extreme / B_perm
    else
        for draw in 1:B_perm
            for b in 1:B_blk
                shuffle!(rng, work_arms[b])
            end
            null_distribution[draw] = _eval_cluster_contrast(
                work_arms, perm_block_summaries, block_counts_hi, block_counts_ref, paired_blocks,
            )
        end
        extreme = count(t -> abs(t) >= abs(estimate) - 1e-12, null_distribution)
        p_value = (1 + extreme) / (1 + B_perm)
    end

    ci = _cluster_summary_t_ci(
        perm_block_arms, perm_block_summaries, block_counts_hi, block_counts_ref,
        paired_blocks, estimate, Float64(alpha),
    )

    summary_df = if block === nothing
        DataFrame(
            cluster = cluster_levels,
            arm = cluster_arms_raw,
            n = cluster_n,
            summary = cluster_sums,
        )
    else
        DataFrame(
            cluster = cluster_levels,
            arm = cluster_arms_raw,
            block = cluster_blocks,
            n = cluster_n,
            summary = cluster_sums,
        )
    end

    metadata = (;
        method,
        permutation_scope,
        min_attainable_p_value,
        min_p_exceeds_alpha = min_attainable_p_value > Float64(alpha),
        n_permutations = B_perm,
        exact_total_permutations = total_perms_big <= typemax(Int) ? Int(total_perms_big) : Float64(total_perms_big),
        n_clusters_total = G,
        n_clusters_hi,
        n_clusters_ref,
        n_blocks,
        paired_blocks,
        contrast_type = paired_blocks ? :average_within_block_difference : :difference_of_cluster_means,
        ci_method = ci.ci_method,
        alpha = Float64(alpha),
        level = 1.0 - Float64(alpha),
        trt,
        outcome,
        cluster,
        block,
        arm_hi,
        arm_ref,
        covariates = covs,
        covariate_adjustment = isempty(covs) ? :unadjusted : Symbol("$(family)_residuals"),
        family,
        handle_missing,
        n_rows_input = nrow(df),
        n_rows_used = nrow(sub_df),
    )

    return ClusterPermutationResult(
        estimate, p_value, ci.se, ci.lower, ci.upper, ci.df,
        ci.t_stat, ci.t_p_value, method, B_perm,
        n_clusters_hi, n_clusters_ref, n_blocks,
        summary_df, null_distribution, metadata,
    )
end
