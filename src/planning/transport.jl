"""Domain transport weights for estimation under selection / environment shift."""

"""
    domain_transport_weights(data, domain; target, source=nothing, trunc=0.01) -> Vector{Float64}

Stabilised IPTW-style weights for transporting from observed domains to `target`.

When `domain` is binary / two-level and `source` is omitted, uses all non-target
rows as source. Weights are ``w_i = P(D=target) / P(D=d_i)`` clipped away from
zero (simple marginal transport; no outcome model).
"""
function domain_transport_weights(
    data::DataFrame,
    domain::Symbol;
    target,
    source = nothing,
    trunc::Float64 = 0.01,
)
    hasproperty(data, domain) || throw(ArgumentError("missing domain column :$domain"))
    d = data[!, domain]
    n = length(d)
    n == 0 && return Float64[]
    levels = unique(d)
    target in levels || throw(ArgumentError("target $target not in domain levels=$levels"))
    if source !== nothing
        source in levels || throw(ArgumentError("source $source not in domain levels=$levels"))
    end
    # Empirical domain probabilities
    p = Dict{Any, Float64}()
    for lev in levels
        p[lev] = count(==(lev), d) / n
    end
    p_t = max(p[target], trunc)
    w = Vector{Float64}(undef, n)
    for i in 1:n
        di = d[i]
        if source !== nothing && di != source && di != target
            w[i] = 0.0
            continue
        end
        p_d = max(get(p, di, trunc), trunc)
        w[i] = p_t / p_d
    end
    # Normalise to mean 1 on positive weights
    pos = w .> 0
    if any(pos)
        w[pos] ./= mean(w[pos])
    end
    return w
end

"""
    transport_weighted_mean(values, weights) -> Float64

Weighted mean ``∑ w_i y_i / ∑ w_i``.
"""
function transport_weighted_mean(values::AbstractVector{<:Real}, weights::AbstractVector{<:Real})
    length(values) == length(weights) || throw(ArgumentError("length mismatch"))
    sw = sum(weights)
    sw ≈ 0 && throw(ArgumentError("weights sum to zero"))
    return sum(weights .* values) / sw
end

function _transport_fit_predict_logistic(
    X_train::Matrix{Float64},
    y_train::Vector{Float64},
    X_pred::Matrix{Float64};
    clip::Float64 = 1e-3,
)
    yb = clamp.(y_train, 0.0, 1.0)
    p_raw = try
        m = GLM.glm(X_train, yb, Binomial(), LogitLink())
        clamp.(Float64.(vec(GLM.predict(m, X_pred))), 0.0, 1.0)
    catch
        γ = _fit_weighted_binomial_glm(X_train, yb, ones(Float64, length(yb)); ridge = 1e-6)
        _expit_stable.(X_pred * γ)
    end
    return clamp.(p_raw, clip, 1.0 - clip)
end

"""
    run_transport_dr(data, outcome, treatment, covariates, domain; target_domain, treat_val=1, control_val=0, level=0.95, clip=1e-3) -> NamedTuple

Doubly robust covariate-conditional target-population ATE estimator transporting from
source (`domain != target_domain`) to target (`domain == target_domain`), implementing
Dahabreh et al. (2020, *Statistics in Medicine*, doi:10.1002/sim.8426).

Let ``S_i = \\mathbb{1}(\\text{domain}_i = \\text{target\\_domain})`` and
``\\hat{\\pi}_S = n^{-1} \\sum_{i=1}^n S_i``. Fits:
1. Participation probabilities ``\\hat{p}_S(X) = \\widehat{\\Pr}(S = 1 \\mid X)`` (clamped to
   `[clip, 1 - clip]`) and odds ``\\hat{\\omega}(X) = \\hat{p}_S(X) / (1 - \\hat{p}_S(X))``.
2. Source treatment propensities ``\\hat{e}_a(X) = \\widehat{\\Pr}(A = a \\mid S = 0, X)``
   (clamped to `[clip, 1 - clip]`).
3. Source outcome regressions ``\\hat{\\mu}_a(X) = \\widehat{\\mathbb{E}}[Y \\mid S = 0, A = a, X]``
   for ``a \\in \\{\\text{treat\\_val}, \\text{control\\_val}\\}`` via arm-specific OLS.

Computes the augmented target potential outcome means ``\\hat{\\psi}_a`` and efficient
influence functions:

``\\phi_{a,i} = \\frac{1}{\\hat{\\pi}_S} \\left[ \\mathbb{1}(S_i = 0) \\frac{\\mathbb{1}(A_i = a)}{\\hat{e}_a(X_i)} \\hat{\\omega}(X_i) (Y_i - \\hat{\\mu}_a(X_i)) + \\mathbb{1}(S_i = 1)(\\hat{\\mu}_a(X_i) - \\hat{\\psi}_a) \\right]``

and returns `(estimate, ate, psi_1, psi_0, se, ci_lower, ci_upper, ic, n, n_source, n_target, method = :transport_dr)`.
Outcome and treatment values in target rows (`S == 1`) are not accessed and may be `missing`.
"""
function run_transport_dr(
    data::AbstractDataFrame,
    outcome::Symbol,
    treatment::Symbol,
    covariates::AbstractVector{Symbol},
    domain::Symbol;
    target_domain,
    treat_val = 1,
    control_val = 0,
    level::Real = 0.95,
    clip::Real = 1e-3,
)
    level_f = Float64(level)
    clip_f = Float64(clip)
    0.0 < level_f < 1.0 || throw(ArgumentError("level must lie strictly between 0 and 1, got $level"))
    0.0 < clip_f < 0.5 || throw(ArgumentError("clip must lie strictly between 0 and 0.5, got $clip"))

    for col in (domain, treatment, outcome)
        hasproperty(data, col) || throw(ArgumentError("missing required column :$col"))
    end
    cov_list = collect(Symbol, covariates)
    missing_covs = [c for c in cov_list if !hasproperty(data, c)]
    isempty(missing_covs) || throw(ArgumentError(
        "missing covariate column(s): $(join(string.(missing_covs), ", "))",
    ))

    n = nrow(data)
    n > 0 || throw(ArgumentError("data must be non-empty"))

    dcol = data[!, domain]
    any(ismissing, dcol) && throw(ArgumentError("domain column :$domain contains missing values"))
    S_bool = Bool[dcol[i] == target_domain for i in 1:n]
    S_vec = Float64.(S_bool)
    tgt_idx = findall(S_bool)
    src_idx = findall(!, S_bool)
    !isempty(tgt_idx) || throw(ArgumentError(
        "no target rows match target_domain=$(repr(target_domain)) in column :$domain",
    ))
    !isempty(src_idx) || throw(ArgumentError(
        "no source rows (domain != $(repr(target_domain))) in column :$domain",
    ))

    A_src = data[src_idx, treatment]
    Y_src_raw = data[src_idx, outcome]
    any(ismissing, A_src) && throw(ArgumentError("treatment column :$treatment contains missing values in source domain"))
    any(ismissing, Y_src_raw) && throw(ArgumentError("outcome column :$outcome contains missing values in source domain"))
    Y_src = Float64[Float64(v) for v in Y_src_raw]
    all(isfinite, Y_src) || throw(ArgumentError("outcome column :$outcome contains non-finite values in source domain"))

    src_treat_rel = findall(==(treat_val), A_src)
    src_ctrl_rel = findall(==(control_val), A_src)
    !isempty(src_treat_rel) || throw(ArgumentError(
        "no source rows with $treatment == $(repr(treat_val))",
    ))
    !isempty(src_ctrl_rel) || throw(ArgumentError(
        "no source rows with $treatment == $(repr(control_val))",
    ))
    src_treat_idx = src_idx[src_treat_rel]
    src_ctrl_idx = src_idx[src_ctrl_rel]

    X = covariate_design_matrix(data, cov_list)

    # 1. Participation probability P̂(S=1 | X) and participation odds ω̂(X)
    p_S = _transport_fit_predict_logistic(X, S_vec, X; clip = clip_f)
    omega = p_S ./ (1.0 .- p_S)

    # 2. Source treatment propensity ê_a(X) = P̂(A=a | S=0, X)
    X_src = X[src_idx, :]
    is_treat_src = Float64[a == treat_val ? 1.0 : 0.0 for a in A_src]
    e1_src = _transport_fit_predict_logistic(X_src, is_treat_src, X_src; clip = clip_f)
    binary_src = all(a -> a == treat_val || a == control_val, A_src)
    e0_src = if binary_src
        1.0 .- e1_src
    else
        is_ctrl_src = Float64[a == control_val ? 1.0 : 0.0 for a in A_src]
        _transport_fit_predict_logistic(X_src, is_ctrl_src, X_src; clip = clip_f)
    end

    # 3. Source outcome regressions μ̂_a(X) = Ê[Y | S=0, A=a, X]
    β1 = _fit_weighted_gaussian_glm(
        X[src_treat_idx, :],
        Y_src[src_treat_rel],
        ones(Float64, length(src_treat_idx)),
    )
    β0 = _fit_weighted_gaussian_glm(
        X[src_ctrl_idx, :],
        Y_src[src_ctrl_rel],
        ones(Float64, length(src_ctrl_idx)),
    )
    mu1 = X * β1
    mu0 = X * β0

    # 4. Target means ψ̂_a, EIFs φ_{a,i}, and target ATE τ̂_target
    pi_S = length(tgt_idx) / n
    aug1 = zeros(Float64, n)
    aug0 = zeros(Float64, n)
    @inbounds for (k, i) in enumerate(src_idx)
        if A_src[k] == treat_val
            aug1[i] = (omega[i] / e1_src[k]) * (Y_src[k] - mu1[i])
        end
        if A_src[k] == control_val
            aug0[i] = (omega[i] / e0_src[k]) * (Y_src[k] - mu0[i])
        end
    end

    psi_1 = mean(aug1 .+ S_vec .* mu1) / pi_S
    psi_0 = mean(aug0 .+ S_vec .* mu0) / pi_S
    estimate = psi_1 - psi_0

    phi_1 = (aug1 .+ S_vec .* (mu1 .- psi_1)) ./ pi_S
    phi_0 = (aug0 .+ S_vec .* (mu0 .- psi_0)) ./ pi_S
    ic = phi_1 .- phi_0

    se = sqrt(sum(abs2, ic) / n^2)
    ci_lower, ci_upper = wald_ci(estimate, se; alpha = 1.0 - level_f)

    return (
        estimate = estimate,
        ate = estimate,
        psi_1 = psi_1,
        psi_0 = psi_0,
        se = se,
        ci_lower = ci_lower,
        ci_upper = ci_upper,
        ic = ic,
        n = n,
        n_source = length(src_idx),
        n_target = length(tgt_idx),
        method = :transport_dr,
    )
end
