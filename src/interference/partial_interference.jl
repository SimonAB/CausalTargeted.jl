"""Partial-interference IPW cluster-level estimators under Bernoulli allocation policies."""

function _extract_binary_treatment(col, name::Symbol)::Vector{Float64}
    any(ismissing, col) && throw(ArgumentError(
        "treatment column :$name contains missing values; apply missing-data handling first",
    ))
    n = length(col)
    a = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        v = col[i]
        if v isa Bool
            a[i] = v ? 1.0 : 0.0
        elseif v isa Real && isfinite(v) && (v == 0 || v == 1)
            a[i] = Float64(v)
        else
            throw(ArgumentError(
                "treatment column :$name must contain binary 0/1 (or Bool) values; got $(repr(v)) at row $i",
            ))
        end
    end
    has0 = any(==(0.0), a)
    has1 = any(==(1.0), a)
    (has0 && has1) || throw(ArgumentError(
        "treatment column :$name must contain both treated (1) and untreated (0) observations",
    ))
    return a
end

function _extract_finite_outcome(col, name::Symbol)::Vector{Float64}
    any(ismissing, col) && throw(ArgumentError(
        "outcome column :$name contains missing values; apply missing-data handling first",
    ))
    n = length(col)
    y = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        v = col[i]
        if v isa Bool
            y[i] = v ? 1.0 : 0.0
        elseif v isa Real && isfinite(v)
            y[i] = Float64(v)
        else
            throw(ArgumentError(
                "outcome column :$name must contain finite real values; got $(repr(v)) at row $i",
            ))
        end
    end
    return y
end

function _fit_partial_interference_propensity(
    df::AbstractDataFrame,
    a::Vector{Float64},
    covs::Vector{Symbol},
    clip::Float64,
)
    n = length(a)
    if isempty(covs)
        X = ones(Float64, n, 1)
        p_raw = clamp(mean(a), 1e-12, 1.0 - 1e-12)
        e_raw = fill(p_raw, n)
        e_hat = clamp.(e_raw, clip, 1.0 - clip)
        return X, e_raw, e_hat
    end

    schema = fit_covariate_schema(df, covs)
    X = design_matrix(schema, df)
    e_raw = try
        m = GLM.glm(X, a, Binomial(), LogitLink(); dropcollinear = true)
        Float64.(GLM.predict(m))
    catch
        coef = _fit_weighted_binomial_glm(X, a, ones(Float64, n))
        _predict_canonical_glm(X, coef, :binomial)
    end
    e_raw = clamp.(e_raw, 1e-12, 1.0 - 1e-12)
    e_hat = clamp.(e_raw, clip, 1.0 - clip)
    return X, e_raw, e_hat
end

function _fit_partial_interference_obs_weights(
    df::AbstractDataFrame,
    X::Matrix{Float64},
    a::Vector{Float64},
    r_obs::BitVector,
    clip::Float64,
)
    n = length(a)
    all(r_obs) && return ones(Float64, n)
    any(r_obs) || throw(ArgumentError("outcome column has no observed values"))
    r_num = Float64.(r_obs)
    X_obs = hcat(X, a)
    p_raw = try
        m = GLM.glm(X_obs, r_num, Binomial(), LogitLink(); dropcollinear = true)
        Float64.(GLM.predict(m))
    catch
        coef = _fit_weighted_binomial_glm(X_obs, r_num, ones(Float64, n))
        _predict_canonical_glm(X_obs, coef, :binomial)
    end
    p_hat = clamp.(p_raw, clip, 1.0)
    w = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        w[i] = r_obs[i] ? (1.0 / p_hat[i]) : 0.0
    end
    return w
end

function _cluster_weight_stats(log_w::AbstractVector{Float64})
    m = maximum(log_w)
    w = exp.(log_w .- m)
    s1 = sum(w)
    s2 = sum(abs2, w)
    ess = s2 > 0.0 ? (s1 * s1) / s2 : 0.0
    max_share = s1 > 0.0 ? maximum(w) / s1 : 1.0
    return ess, max_share
end

function _hajek_cluster_mean_ic(
    log_weights::AbstractVector{Float64},
    outcome_contributions::AbstractVector{Float64},
    fractions::AbstractVector{Float64},
    S::Matrix{Float64},
    S_tilde::Matrix{Float64},
    I_theta_inv::Matrix{Float64},
    label::AbstractString,
)
    K = length(log_weights)
    log_scale = -Inf
    for k in eachindex(log_weights)
        if fractions[k] > 0.0
            log_scale = max(log_scale, log_weights[k])
        end
    end
    isfinite(log_scale) || throw(ArgumentError(
        "zero total IPW weight for $label; check positivity or treatment support",
    ))
    # A shared scale cancels from the Hájek ratio and its influence function.
    # Use only clusters that can contribute to this arm when selecting it.
    weights = map(log_weights, fractions) do log_weight, fraction
        fraction > 0.0 ? exp(log_weight - log_scale) : 0.0
    end
    D = weights .* fractions
    D_bar = mean(D)
    mu_hat = dot(weights, outcome_contributions) / sum(D)
    psi = weights .* outcome_contributions .- mu_hat .* D

    # M-estimator sandwich adjustment for nuisance propensity parameter theta_hat:
    # G_hat = (1/K) * sum_k d psi_k / d theta^T = -(1/K) * sum_k psi_k * S_tilde_k^T
    p = size(S, 2)
    G_hat = zeros(Float64, p)
    @inbounds for k in 1:K
        pk = psi[k]
        for j in 1:p
            G_hat[j] -= pk * S_tilde[k, j]
        end
    end
    G_hat ./= K

    # Correction vector proj = I_theta_inv' * G_hat
    adj_weights = I_theta_inv * G_hat
    phi = Vector{Float64}(undef, K)
    inv_D_bar = 1.0 / D_bar
    @inbounds for k in 1:K
        corr = 0.0
        for j in 1:p
            corr += adj_weights[j] * S[k, j]
        end
        phi[k] = (psi[k] + corr) * inv_D_bar
    end
    phi .-= mean(phi)
    return mu_hat, phi
end

function _interference_summary(
    est::Float64,
    ic::Vector{Float64},
    K::Int,
    level::Float64,
)
    ic_c = ic .- mean(ic)
    var_est = sum(abs2, ic_c) / (K * (K - 1))
    se = sqrt(max(var_est, 0.0))
    crit = quantile(Distributions.TDist(K - 1), 1.0 - (1.0 - level) / 2.0)
    return (;
        estimate = est,
        se = se,
        ci_lower = est - crit * se,
        ci_upper = est + crit * se,
        cluster_ic = ic_c,
    )
end

"""
    run_partial_interference(
        data::AbstractDataFrame,
        outcome::Symbol,
        treatment::Symbol,
        covariates::AbstractVector{Symbol} = Symbol[];
        cluster::Symbol,
        allocation_probs::Tuple{Real, Real} = (0.3, 0.7),
        level::Float64 = 0.95,
        clip::Float64 = 1e-3,
        handle_missing::Symbol = :drop,
    ) -> NamedTuple

Estimate direct, spillover (indirect), total, and overall causal effects under
partial interference with independent clusters ``k = 1, \\dots, K`` and Type-B
Bernoulli allocation probabilities ``(\\alpha_0, \\alpha_1)`` (Hudgens & Halloran
2008, *JASA*, doi:10.1198/016214508000000292; Tchetgen Tchetgen & VanderWeele
2012, *Stat. Methods Med. Res.*, doi:10.1177/0962280210386779).

Individual treatment propensity ``\\hat{e}_{ki} = \\widehat{\\Pr}(A_{ki} = 1 \\mid X_{ki})``
is fitted by pooled logistic regression when `covariates` is non-empty (or the
sample treatment rate otherwise), clipped to ``[\\text{clip}, 1 - \\text{clip}]``.
Cluster-level assignment likelihood ratios
``\\pi(A_k; \\alpha) / \\hat{f}(A_k \\mid X_k)`` are evaluated in log-space for
numerical stability, and potential outcome means ``\\hat{\\mu}(a, \\alpha)`` and
``\\hat{\\mu}(\\alpha)`` use Hájek normalisation across clusters with exact
cluster-level M-estimation sandwich variance (accounting for propensity parameter
estimation) and ``t_{K-1}`` critical values.

`handle_missing` controls outcome missingness: `:drop` (default) drops rows with
missing outcome, treatment, cluster, or covariate values; `:ipcw` drops missing
treatment, cluster, or covariate rows and applies inverse-probability-of-observation
weighting ``1 / \\widehat{\\Pr}(R_{ki} = 1 \\mid A_{ki}, X_{ki})`` before cluster
aggregation.

Returns a `NamedTuple` containing effect summaries (`direct_alpha1`,
`direct_alpha0`, `indirect`, `spillover`, `total`, `overall` — each with
`estimate`, `se`, `ci_lower`, `ci_upper`, `cluster_ic`), marginal `means`,
`cluster_ic`, `K`, `n_obs`, `cluster_ids`, `allocation_probs`, `level`, `clip`,
`handle_missing`, `propensity`, `propensity_diagnostics`
(`min_propensity`, `max_propensity`, `cluster_ess`, `max_weight_share`,
`positivity_ok`), and `method = :partial_interference_ipw`.
"""
function run_partial_interference(
    data::AbstractDataFrame,
    outcome::Symbol,
    treatment::Symbol,
    covariates::AbstractVector{Symbol} = Symbol[];
    cluster::Symbol,
    allocation_probs::Tuple{Real, Real} = (0.3, 0.7),
    level::Float64 = 0.95,
    clip::Float64 = 1e-3,
    handle_missing::Symbol = :drop,
)
    covs = collect(Symbol, covariates)
    alpha0 = Float64(allocation_probs[1])
    alpha1 = Float64(allocation_probs[2])
    (0.0 < alpha0 < 1.0 && 0.0 < alpha1 < 1.0) || throw(ArgumentError(
        "allocation_probs must lie strictly in (0, 1); got $allocation_probs",
    ))
    0.0 < level < 1.0 || throw(ArgumentError(
        "level must lie strictly in (0, 1); got $level",
    ))
    0.0 < clip < 0.5 || throw(ArgumentError(
        "clip must lie strictly in (0, 0.5); got $clip",
    ))
    handle_missing in (:drop, :ipcw) || throw(ArgumentError(
        "handle_missing must be :drop or :ipcw; got :$handle_missing",
    ))

    hasproperty(data, outcome) || throw(ArgumentError("outcome column :$outcome not found in data"))
    hasproperty(data, treatment) || throw(ArgumentError("treatment column :$treatment not found in data"))
    hasproperty(data, cluster) || throw(ArgumentError("cluster column :$cluster not found in data"))
    for c in covs
        hasproperty(data, c) || throw(ArgumentError("covariate column :$c not found in data"))
    end
    treatment === outcome && throw(ArgumentError("treatment and outcome must be distinct columns"))
    cluster === outcome && throw(ArgumentError("cluster and outcome must be distinct columns"))
    cluster === treatment && throw(ArgumentError("cluster and treatment must be distinct columns"))

    req_base = unique(vcat([treatment, cluster], covs))
    req_all = unique(vcat([outcome], req_base))
    df_work = handle_missing === :drop ? dropmissing(data, req_all) : dropmissing(data, req_base)
    n_work = nrow(df_work)
    n_work > 0 || throw(ArgumentError("no complete rows remain after handle_missing=:$handle_missing"))

    r_obs = BitVector(.!ismissing.(df_work[!, outcome]))
    any(r_obs) || throw(ArgumentError("outcome column :$outcome has no observed values"))
    y_col = df_work[!, outcome]
    y = Vector{Float64}(undef, n_work)
    @inbounds for i in 1:n_work
        if r_obs[i]
            v = y_col[i]
            if v isa Bool
                y[i] = v ? 1.0 : 0.0
            elseif v isa Real && isfinite(v)
                y[i] = Float64(v)
            else
                throw(ArgumentError(
                    "outcome column :$outcome must contain finite real values; got $(repr(v)) at row $i",
                ))
            end
        else
            y[i] = 0.0
        end
    end

    a = _extract_binary_treatment(df_work[!, treatment], treatment)
    cl_raw = df_work[!, cluster]

    # Group row indices by cluster in deterministic encounter order.
    cluster_ids = eltype(cl_raw)[]
    cluster_map = Dict{eltype(cl_raw), Int}()
    cluster_rows = Vector{Int}[]
    for i in eachindex(cl_raw)
        cid = cl_raw[i]
        idx = get(cluster_map, cid, 0)
        if idx == 0
            idx = length(cluster_ids) + 1
            cluster_map[cid] = idx
            push!(cluster_ids, cid)
            push!(cluster_rows, Int[])
        end
        push!(cluster_rows[idx], i)
    end
    K = length(cluster_ids)
    K >= 2 || throw(ArgumentError(
        "partial interference requires at least 2 independent clusters; got $K",
    ))

    X, e_raw, e_hat = _fit_partial_interference_propensity(df_work, a, covs, Float64(clip))
    obs_w = handle_missing === :ipcw ?
        _fit_partial_interference_obs_weights(df_work, X, a, r_obs, Float64(clip)) :
        ones(Float64, n_work)
    p = size(X, 2)

    # Cluster propensity score vectors S_k (for score equation) and S_tilde_k
    # (for d log w / d theta on unclipped units), plus Fisher information I_theta.
    S = zeros(Float64, K, p)
    S_tilde = zeros(Float64, K, p)
    I_theta = transpose(X) * ((e_raw .* (1.0 .- e_raw)) .* X) / K

    log_weights = Matrix{Float64}(undef, K, 2)
    untreated_fraction = Vector{Float64}(undef, K)
    treated_fraction = Vector{Float64}(undef, K)
    marginal_fraction = Vector{Float64}(undef, K)
    untreated_outcome = Vector{Float64}(undef, K)
    treated_outcome = Vector{Float64}(undef, K)

    log_a0 = log(alpha0)
    log_1ma0 = log1p(-alpha0)
    log_a1 = log(alpha1)
    log_1ma1 = log1p(-alpha1)
    upper_clip = 1.0 - Float64(clip)

    @inbounds for k in 1:K
        rows = cluster_rows[k]
        nk = length(rows)
        inv_nk = 1.0 / nk

        ell_a0 = 0.0
        ell_a1 = 0.0
        sum_y_a0 = 0.0
        sum_y_a1 = 0.0
        sum_w_a0 = 0.0
        sum_w_a1 = 0.0
        for i in rows
            ai = a[i]
            ei = e_hat[i]
            eraw_i = e_raw[i]
            wi = obs_w[i]
            if ai == 1.0
                ell_a0 += log_a0 - log(ei)
                ell_a1 += log_a1 - log(ei)
                sum_w_a1 += wi
                sum_y_a1 += wi * y[i]
            else
                ell_a0 += log_1ma0 - log1p(-ei)
                ell_a1 += log_1ma1 - log1p(-ei)
                sum_w_a0 += wi
                sum_y_a0 += wi * y[i]
            end

            resid_raw = ai - eraw_i
            unclipped = (clip < eraw_i < upper_clip)
            for j in 1:p
                xij = X[i, j]
                S[k, j] += resid_raw * xij
                if unclipped
                    S_tilde[k, j] += resid_raw * xij
                end
            end
        end
        log_weights[k, 1] = ell_a0
        log_weights[k, 2] = ell_a1
        untreated_fraction[k] = sum_w_a0 * inv_nk
        treated_fraction[k] = sum_w_a1 * inv_nk
        marginal_fraction[k] = (sum_w_a0 + sum_w_a1) * inv_nk
        untreated_outcome[k] = sum_y_a0 * inv_nk
        treated_outcome[k] = sum_y_a1 * inv_nk
    end

    # Centre S in case fallback ridge or numerical rounding left tiny non-zero score sum
    for j in 1:p
        s_mean = mean(@view S[:, j])
        @inbounds for k in 1:K
            S[k, j] -= s_mean
        end
    end
    I_theta_inv = pinv(I_theta; rtol = 1e-10)

    log_w0 = view(log_weights, :, 1)
    log_w1 = view(log_weights, :, 2)
    marginal_outcome = untreated_outcome .+ treated_outcome
    # For a given arm the Bernoulli probability of own treatment also cancels.
    mu_0_a0, phi_0_a0 = _hajek_cluster_mean_ic(log_w0, untreated_outcome, untreated_fraction, S, S_tilde, I_theta_inv, "μ(0, α0)")
    mu_1_a0, phi_1_a0 = _hajek_cluster_mean_ic(log_w0, treated_outcome, treated_fraction, S, S_tilde, I_theta_inv, "μ(1, α0)")
    mu_0_a1, phi_0_a1 = _hajek_cluster_mean_ic(log_w1, untreated_outcome, untreated_fraction, S, S_tilde, I_theta_inv, "μ(0, α1)")
    mu_1_a1, phi_1_a1 = _hajek_cluster_mean_ic(log_w1, treated_outcome, treated_fraction, S, S_tilde, I_theta_inv, "μ(1, α1)")
    mu_a0, phi_a0 = _hajek_cluster_mean_ic(log_w0, marginal_outcome, marginal_fraction, S, S_tilde, I_theta_inv, "μ(α0)")
    mu_a1, phi_a1 = _hajek_cluster_mean_ic(log_w1, marginal_outcome, marginal_fraction, S, S_tilde, I_theta_inv, "μ(α1)")

    ess0, share0 = _cluster_weight_stats(log_w0)
    ess1, share1 = _cluster_weight_stats(log_w1)
    min_propensity = minimum(e_hat)
    max_propensity = maximum(e_hat)
    cluster_ess = min(ess0, ess1)
    max_weight_share = max(share0, share1)
    prop_floor = max(Float64(clip), 1e-4)
    positivity_ok = min_propensity > prop_floor &&
        max_propensity < 1.0 - prop_floor &&
        cluster_ess >= 2.0 &&
        max_weight_share <= 0.5 + 1e-12
    propensity_diagnostics = (;
        min_propensity,
        max_propensity,
        cluster_ess,
        max_weight_share,
        positivity_ok,
    )

    de1_res = _interference_summary(mu_1_a1 - mu_0_a1, phi_1_a1 .- phi_0_a1, K, Float64(level))
    de0_res = _interference_summary(mu_1_a0 - mu_0_a0, phi_1_a0 .- phi_0_a0, K, Float64(level))
    ie_res = _interference_summary(mu_0_a1 - mu_0_a0, phi_0_a1 .- phi_0_a0, K, Float64(level))
    te_res = _interference_summary(mu_1_a1 - mu_0_a0, phi_1_a1 .- phi_0_a0, K, Float64(level))
    oe_res = _interference_summary(mu_a1 - mu_a0, phi_a1 .- phi_a0, K, Float64(level))

    mu00_res = _interference_summary(mu_0_a0, phi_0_a0, K, Float64(level))
    mu10_res = _interference_summary(mu_1_a0, phi_1_a0, K, Float64(level))
    mu01_res = _interference_summary(mu_0_a1, phi_0_a1, K, Float64(level))
    mu11_res = _interference_summary(mu_1_a1, phi_1_a1, K, Float64(level))
    mua0_res = _interference_summary(mu_a0, phi_a0, K, Float64(level))
    mua1_res = _interference_summary(mu_a1, phi_a1, K, Float64(level))

    return (;
        direct_alpha1 = de1_res,
        direct_alpha0 = de0_res,
        indirect = ie_res,
        spillover = ie_res,
        total = te_res,
        overall = oe_res,
        means = (;
            mu_0_alpha0 = mu00_res,
            mu_1_alpha0 = mu10_res,
            mu_0_alpha1 = mu01_res,
            mu_1_alpha1 = mu11_res,
            mu_alpha0 = mua0_res,
            mu_alpha1 = mua1_res,
        ),
        cluster_ic = (;
            direct_alpha1 = de1_res.cluster_ic,
            direct_alpha0 = de0_res.cluster_ic,
            indirect = ie_res.cluster_ic,
            total = te_res.cluster_ic,
            overall = oe_res.cluster_ic,
        ),
        K = K,
        n_obs = count(r_obs),
        n_rows = n_work,
        cluster_ids = cluster_ids,
        allocation_probs = (alpha0, alpha1),
        level = Float64(level),
        clip = Float64(clip),
        handle_missing = handle_missing,
        method = :partial_interference_ipw,
        propensity = e_hat,
        propensity_diagnostics = propensity_diagnostics,
    )
end
