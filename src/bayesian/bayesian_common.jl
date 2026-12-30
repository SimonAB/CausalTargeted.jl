# Shared primitives for hierarchical Bayesian cluster models
# (affine design reparameterisation, cluster indexing, weighted Schur-complement
# block solver, Gauss-Hermite quadrature, PSIS refinement, and contrast summaries).

"""
Exact invertible linear reparameterisation `X_std = X * A` (`β = A * β_std`).

Because `X * β == X_std * β_std` identically, transforming the prior via
`μ_std = A⁻¹ * μ₀` and `V_std = A⁻¹ * V₀ * A⁻ᵀ` preserves the exact Bayesian
model while improving numerical conditioning of the global system.
"""
struct FrozenAffineDesignTransform
    A::Matrix{Float64}
    A_inv::Matrix{Float64}
    intercept_col::Union{Nothing, Int}
    centers::Vector{Float64}
    scales::Vector{Float64}
end

function _detect_intercept_column(X::AbstractMatrix{<:Real})
    n, p = size(X)
    n == 0 && return nothing
    for j in 1:p
        all(i -> X[i, j] == 1.0, 1:n) && return j
    end
    return nothing
end

function _freeze_affine_transform(X::AbstractMatrix{<:Real};
        intercept_col::Union{Nothing, Int} = _detect_intercept_column(X))
    n, p = size(X)
    all(isfinite, X) || throw(ArgumentError("design matrix must be finite"))
    if intercept_col !== nothing
        1 <= intercept_col <= p || throw(ArgumentError("intercept_col must lie in 1:$p"))
        if n > 0 && !all(i -> X[i, intercept_col] == 1.0, 1:n)
            throw(ArgumentError("declared intercept_col must be identically 1.0"))
        end
    end
    centers = zeros(p)
    scales = ones(p)
    A = Matrix{Float64}(I, p, p)
    A_inv = Matrix{Float64}(I, p, p)
    if n > 1
        for j in 1:p
            j == intercept_col && continue
            col = view(X, :, j)
            s = std(col)
            if isfinite(s) && s > 0
                scales[j] = s
                A[j, j] = 1.0 / s
                A_inv[j, j] = s
                if intercept_col !== nothing
                    c = mean(col)
                    centers[j] = c
                    # X_std[:, j] = (X[:, j] - c * X[:, int]) / s
                    A[intercept_col, j] = -c / s
                    A_inv[intercept_col, j] = c
                end
            end
        end
    end
    return FrozenAffineDesignTransform(A, A_inv, intercept_col, centers, scales)
end

_apply_affine_transform(X::AbstractMatrix{<:Real}, t::FrozenAffineDesignTransform) =
    Matrix{Float64}(X) * t.A

function _build_cluster_affine_transform(X_obs::AbstractMatrix{<:Real}, p::Int, standardize::Bool)
    return standardize ? _freeze_affine_transform(X_obs) :
        FrozenAffineDesignTransform(Matrix{Float64}(I, p, p), Matrix{Float64}(I, p, p),
            _detect_intercept_column(X_obs), zeros(p), ones(p))
end

# ---------------------------------------------------------------------------
# Gauss-Hermite quadrature & scalar logistic helpers
# ---------------------------------------------------------------------------

# Probabilist's Gauss-Hermite nodes and weights for E_{u ~ N(0, 1)}[g(u)]
# via Golub-Welsch on the symmetric tridiagonal Jacobi matrix.
function _standard_normal_gh(Q::Int)
    Q >= 2 || throw(ArgumentError("quadrature order Q must be at least 2"))
    offdiag = [sqrt(Float64(i)) for i in 1:(Q - 1)]
    F = eigen(SymTridiagonal(zeros(Float64, Q), offdiag))
    nodes = Vector{Float64}(F.values)
    weights = [F.vectors[1, q]^2 for q in 1:Q]
    weights ./= sum(weights)
    return (; nodes, weights, log_weights = log.(weights))
end

const _GH_21 = _standard_normal_gh(21)
const _GH_25 = _standard_normal_gh(25)

@inline _cl_logistic(x::Float64) = _expit_stable(x)
@inline _cl_log_logistic(x::Float64) = x >= 0.0 ? -log1p(exp(-x)) : x - log1p(exp(x))

# ---------------------------------------------------------------------------
# Unified cluster index & weighted Schur-complement block solver
# ---------------------------------------------------------------------------

struct _ClusterIndex{T}
    n::Int
    p::Int
    K::Int
    X::Matrix{Float64}
    y::Vector{Float64}
    cluster_levels::Vector{T}
    cluster_index::Vector{Int}
    cluster_rows::Vector{Vector{Int}}
    cluster_sizes::Vector{Int}
end

function _build_cluster_index(X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real},
        cluster_ids::AbstractVector;
        validate_y::Function = yi -> isfinite(yi),
        invalid_msg::String = "hierarchical model inputs must be finite")
    n, p = size(X)
    p > 0 || throw(ArgumentError("design matrix must contain at least one column"))
    length(y) == n || throw(DimensionMismatch("outcome length must match design rows"))
    length(cluster_ids) == n || throw(DimensionMismatch("cluster_ids length must match design rows"))
    all(isfinite, X) && all(validate_y, y) || throw(ArgumentError(invalid_msg))
    any(ismissing, cluster_ids) && throw(ArgumentError("cluster_ids must not contain missing values"))
    Xf = Matrix{Float64}(X)
    yf = Float64.(y)
    levels, cidx, rows_by_cluster = _cluster_rows(cluster_ids)
    sizes = length.(rows_by_cluster)
    return _ClusterIndex(n, p, length(levels), Xf, yf, levels, cidx, rows_by_cluster, sizes)
end

# Keep the same encounter order in the variational and Laplace likelihoods.
function _cluster_rows(cluster_ids::AbstractVector)
    n = length(cluster_ids)
    T = nonmissingtype(eltype(cluster_ids))
    levels = Vector{T}()
    level_to_idx = Dict{T, Int}()
    cidx = Vector{Int}(undef, n)
    rows_by_cluster = Vector{Vector{Int}}()
    @inbounds for i in 1:n
        cid = cluster_ids[i]
        idx = get!(level_to_idx, cid) do
            push!(levels, cid)
            push!(rows_by_cluster, Int[])
            length(levels)
        end
        cidx[i] = idx
        push!(rows_by_cluster[idx], i)
    end
    return levels, cidx, rows_by_cluster
end

"""
Exact Gaussian block posterior `q(β, b)` for fixed residual precision `τ_ε` and
cluster precision `τ_b` (including `τ_b = Inf` for the zero-cluster-variance
non-hierarchical limit).
"""
struct HierarchicalGaussianBlockState
    beta_mean::Vector{Float64}
    beta_cov::Matrix{Float64}
    beta_precision_chol::Cholesky{Float64, Matrix{Float64}}
    cluster_mean::Vector{Float64}
    cluster_var::Vector{Float64}
    cluster_cond_var::Vector{Float64}
    beta_cluster_cov::Matrix{Float64}
    residual_precision::Float64
    cluster_precision::Float64
    expected_residual_ss::Float64
    expected_cluster_ss::Float64
end

function _untransform_block_state(state::HierarchicalGaussianBlockState,
        t::FrozenAffineDesignTransform)
    mβ = t.A * state.beta_mean
    Σβ = Matrix(Symmetric(t.A * state.beta_cov * t.A'))
    cov_βb = t.A * state.beta_cluster_cov
    # Precision transforms as A⁻ᵀ Λ_std A⁻¹
    Λ_orig = Matrix(Symmetric(t.A_inv' * Matrix(state.beta_precision_chol) * t.A_inv))
    Λ_chol = cholesky(Symmetric(Λ_orig))
    return HierarchicalGaussianBlockState(
        mβ, Σβ, Λ_chol, copy(state.cluster_mean), copy(state.cluster_var),
        copy(state.cluster_cond_var), cov_βb,
        state.residual_precision, state.cluster_precision,
        state.expected_residual_ss, state.expected_cluster_ss)
end

"""
Unified weighted Schur-complement Gaussian block solve `q(β, b)` for
non-Gaussian hierarchical VI (Jaakkola-Jordan logistic and Laplace-IRLS count)
given observation weights `W`, linear RHS `z_rhs` (or precomputed `xt_rhs` and
`cluster_rhs_sum`), and cluster precision `τ_b` (`Inf` for the `σ_b² = 0` limit).
"""
function _solve_weighted_cluster_block(
        X::Matrix{Float64},
        cluster_rows::Vector{Vector{Int}},
        p::Int, K::Int, n::Int,
        prior_mean::Vector{Float64},
        prior_cov::Matrix{Float64},
        W::AbstractVector{Float64},
        z_rhs::Union{Nothing, AbstractVector{Float64}};
        cluster_precision::Real,
        xt_rhs::Union{Nothing, Vector{Float64}} = nothing,
        cluster_rhs_sum::Union{Nothing, Vector{Float64}} = nothing)
    τb = Float64(cluster_precision)
    (isfinite(τb) && τb > 0) || τb == Inf ||
        throw(ArgumentError("cluster_precision must be positive or Inf"))

    prior_chol = cholesky(Symmetric(prior_cov))
    V0_inv = prior_chol \ Matrix{Float64}(I, p, p)
    rhs_proj = xt_rhs !== nothing ? xt_rhs :
        (n == 0 ? zeros(Float64, p) : Vector{Float64}(X' * z_rhs))
    hβ = (prior_chol \ prior_mean) .+ rhs_proj

    # Q_ββ = V₀⁻¹ + X' diag(W) X
    Λβ = copy(V0_inv)
    if n > 0
        XtW = X' .* reshape(W, 1, n)
        mul!(Λβ, XtW, X, 1.0, 1.0)
    end

    inv_d = zeros(Float64, K)
    s_Wx = zeros(Float64, p, K)
    hk_vec = cluster_rhs_sum !== nothing ? cluster_rhs_sum : zeros(Float64, K)
    if isfinite(τb) && K > 0
        @inbounds for k in 1:K
            rows = cluster_rows[k]
            w_sum = 0.0
            hk = cluster_rhs_sum !== nothing ? cluster_rhs_sum[k] : 0.0
            for i in rows
                wi = W[i]
                w_sum += wi
                if cluster_rhs_sum === nothing
                    hk += z_rhs[i]
                end
                for j in 1:p
                    s_Wx[j, k] += wi * X[i, j]
                end
            end
            if cluster_rhs_sum === nothing
                hk_vec[k] = hk
            end
            dk = τb + w_sum
            inv_dk = 1.0 / dk
            inv_d[k] = inv_dk
            for j2 in 1:p
                sxj2 = s_Wx[j2, k]
                hβ[j2] -= (hk * inv_dk) * sxj2
                for j1 in 1:p
                    Λβ[j1, j2] -= inv_dk * s_Wx[j1, k] * sxj2
                end
            end
        end
    end

    Λβ_chol = cholesky(Symmetric(0.5 .* (Λβ .+ Λβ')))
    Σβ = Matrix(Symmetric(Λβ_chol \ Matrix{Float64}(I, p, p)))
    mβ = Λβ_chol \ hβ

    mb = zeros(Float64, K)
    vb = zeros(Float64, K)
    cov_βb = zeros(Float64, p, K)
    expected_cluster_ss = 0.0
    if isfinite(τb) && K > 0
        Σβ_sx = Vector{Float64}(undef, p)
        @inbounds for k in 1:K
            inv_dk = inv_d[k]
            sx = view(s_Wx, :, k)
            mb[k] = inv_dk * (hk_vec[k] - dot(sx, mβ))
            mul!(Σβ_sx, Σβ, sx)
            for j in 1:p
                cov_βb[j, k] = -inv_dk * Σβ_sx[j]
            end
            vb[k] = inv_dk + (inv_dk * inv_dk) * dot(sx, Σβ_sx)
            expected_cluster_ss += mb[k]^2 + vb[k]
        end
    end

    return HierarchicalGaussianBlockState(
        mβ, Σβ, Λβ_chol, mb, vb, inv_d, cov_βb, 1.0, τb, 0.0, expected_cluster_ss)
end

# ---------------------------------------------------------------------------
# Shared cluster-fit scaffolding & target weighting
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Categorical column normalization & shared cluster-fit scaffolding
# ---------------------------------------------------------------------------

function _encode_bayesian_column(col::AbstractVector)
    T = Base.nonmissingtype(eltype(col))
    if T <: Real
        return col
    elseif T <: AbstractString
        return eltype(col) === T ? col : String[String(x) for x in col]
    elseif StatsModels.DataAPI.refpool(col) !== nothing
        return col
    elseif T <: CategoricalValue
        return categorical(identity.(col))
    elseif T === Symbol
        return String[string(x) for x in col]
    elseif !isempty(col)
        if all(x -> x isa Real, col)
            return Float64[Float64(x) for x in col]
        elseif all(x -> x isa AbstractString || x isa Symbol, col)
            return String[string(x) for x in col]
        elseif all(x -> x isa CategoricalValue, col)
            return _encode_bayesian_column(categorical(identity.(col)))
        end
    end
    return col
end

function _encode_bayesian_frame(frame::DataFrame)
    out = DataFrame()
    for colname in propertynames(frame)
        out[!, colname] = _encode_bayesian_column(frame[!, colname])
    end
    return out
end

function _prepare_cluster_fit_frame(data::AbstractDataFrame, outcome::Symbol,
        treatment::Symbol, covariates::AbstractVector{Symbol},
        cluster::Symbol, handle_missing::Symbol)
    handle_missing in (:error, :mar) || throw(ArgumentError("handle_missing must be :error or :mar"))
    covs = collect(covariates)
    length(unique(covs)) == length(covs) || throw(ArgumentError("covariates must be unique"))
    treatment ∉ covs && outcome ∉ [treatment; covs] ||
        throw(ArgumentError("treatment, outcome and covariates must be distinct"))
    cluster ∉ [outcome; treatment; covs] ||
        throw(ArgumentError("cluster column must be distinct from outcome, treatment and covariates"))
    _validate_requested_columns(data, [outcome, cluster])
    frame = _bayesian_predictor_frame(data, treatment, covs)
    nrow(frame) > 0 || throw(ArgumentError("fitting data must contain at least one row"))
    observed = findall(!ismissing, data[!, outcome])
    length(observed) == nrow(data) || handle_missing == :mar || throw(ArgumentError(
        "missing outcomes require explicit handle_missing=:mar"))
    cids = data[observed, cluster]
    any(ismissing, cids) && throw(ArgumentError("cluster column must not contain missing values"))
    return (; covariates = covs, frame, observed, cids)
end

function _build_cluster_fit_design(frame::DataFrame, observed::Vector{Int},
        treatment::Symbol, covariates::Vector{Symbol}, basis, prior, standardize::Bool)
    enc_frame = _encode_bayesian_frame(frame)
    schema = fit_covariate_schema(enc_frame, [treatment; covariates])
    covariate_schema = fit_covariate_schema(enc_frame, covariates)
    p = length(prior.mean)
    X_all = _bayesian_design(schema, basis, frame, treatment, covariates, frame[!, treatment], p)
    X_obs = X_all[observed, :]
    transform = _build_cluster_affine_transform(X_obs, p, standardize)
    X_std = _apply_affine_transform(X_obs, transform)
    prior_std = _transform_prior(prior, transform)
    feature_names = basis === nothing ? ["(Intercept)"; schema.feature_names] : ["basis_$j" for j in 1:p]
    cat_source = basis === nothing ? enc_frame : frame
    design_metadata = (; feature_names, n_columns = p,
        basis_source = basis === nothing ? :covariate_schema : :user_function,
        adjustment = copy(covariates), categorical_levels = _bayesian_categorical_levels(cat_source),
        treatment_levels = collect(unique(cat_source[!, treatment])),
        standardized = standardize, outcome_scaling = :none)
    return (; schema, covariate_schema, p, X_obs, X_std, transform, prior_std, design_metadata)
end

function _target_row_weights(target::AbstractDataFrame, weighting::Symbol,
        cluster::Union{Nothing, Symbol})
    n = nrow(target)
    if weighting === :individual
        return fill(1.0 / n, n)
    elseif weighting === :cluster
        cluster === nothing && throw(ArgumentError(
            "cluster column must be supplied (or present on fit) for weighting=:cluster"))
        _validate_requested_columns(target, [cluster])
        cids = target[!, cluster]
        any(ismissing, cids) && throw(ArgumentError("target cluster column must not contain missing values"))
        counts = Dict{Any, Int}()
        for c in cids
            counts[c] = get(counts, c, 0) + 1
        end
        K = length(counts)
        return [1.0 / (K * counts[cids[i]]) for i in 1:n]
    else
        throw(ArgumentError("weighting must be :individual or :cluster"))
    end
end

# ---------------------------------------------------------------------------
# PSIS smoothing & operational refinement gates
# ---------------------------------------------------------------------------

# Empirical-Bayes Zhang & Stephens (2009) GPD fit on sorted non-negative
# exceedances x[1] <= ... <= x[M] with x[end] > 0. Includes Vehtari et al. (2024)
# weakly informative prior shrinkage on the shape parameter k.
function _gpd_fit_zhang_stephens(x::Vector{Float64})
    M = length(x)
    x_max = x[end]
    q_idx = max(1, floor(Int, M / 4 + 0.5))
    x_star = x[q_idx]
    if x_star <= 0.0
        pos_idx = findfirst(>(0.0), x)
        x_star = pos_idx === nothing ? x_max : x[pos_idx]
    end
    m = 30 + floor(Int, sqrt(Float64(M)))
    θ_grid = Vector{Float64}(undef, m)
    l_grid = Vector{Float64}(undef, m)
    x_mean = mean(x)
    inv_xmax = 1.0 / x_max
    @inbounds for j in 1:m
        θ = inv_xmax + (1.0 - sqrt(m / (j - 0.5))) / (3.0 * x_star)
        θ_grid[j] = θ
        if abs(θ * x_max) < 1e-10
            σ_θ = x_mean
            k_θ = -θ * σ_θ
        else
            acc = 0.0
            for i in 1:M
                acc += log1p(-θ * x[i])
            end
            k_θ = acc / M
            σ_θ = -k_θ / θ
        end
        l_grid[j] = -M * (log(max(σ_θ, 1e-300)) + k_θ + 1.0)
    end
    l_max = maximum(l_grid)
    w_sum = 0.0
    θ_hat = 0.0
    @inbounds for j in 1:m
        wj = exp(l_grid[j] - l_max)
        w_sum += wj
        θ_hat += wj * θ_grid[j]
    end
    θ_hat /= w_sum
    if abs(θ_hat * x_max) < 1e-10
        σ_hat = x_mean
        k_hat = -θ_hat * σ_hat
    else
        acc = 0.0
        @inbounds for i in 1:M
            acc += log1p(-θ_hat * x[i])
        end
        k_hat = acc / M
        σ_hat = -k_hat / θ_hat
    end
    # Weakly informative prior shrinkage toward k = 0.5 with prior weight 10
    k_hat = (M * k_hat + 10.0 * 0.5) / (M + 10.0)
    return (; k = k_hat, sigma = σ_hat)
end

# Built-in pure-Julia Vehtari et al. (2024) PSIS tail smoother.
function _builtin_psis_smooth_weights(log_ratios::AbstractVector{Float64})
    S = length(log_ratios)
    S > 0 || throw(ArgumentError("log_ratios must be non-empty"))
    if !all(isfinite, log_ratios)
        return (; weights = fill(NaN, S), khat = NaN, ess = NaN)
    end
    if S == 1
        return (; weights = [1.0], khat = 0.0, ess = 1.0)
    end
    max_lr = maximum(log_ratios)
    lr = Float64[Float64(x) - max_lr for x in log_ratios]
    r = exp.(lr)
    M = min(floor(Int, S / 5), floor(Int, 3.0 * sqrt(Float64(S))))
    if M <= 1
        w = r ./ sum(r)
        return (; weights = w, khat = 0.0, ess = 1.0 / sum(abs2, w))
    end
    perm = sortperm(lr)
    cutoff_pos = S - M
    u = r[perm[cutoff_pos]]
    z = Float64[max(0.0, r[perm[cutoff_pos + j]] - u) for j in 1:M]
    if z[end] <= 1e-15
        w = r ./ sum(r)
        return (; weights = w, khat = 0.0, ess = 1.0 / sum(abs2, w))
    end

    gpd = _gpd_fit_zhang_stephens(z)
    k_hat, σ_hat = gpd.k, gpd.sigma
    w_raw = copy(r)
    @inbounds for j in 1:M
        p_j = (j - 0.5) / M
        q_j = if abs(k_hat) < 1e-8
            -σ_hat * log1p(-p_j)
        else
            (σ_hat / k_hat) * expm1(-k_hat * log1p(-p_j))
        end
        w_raw[perm[cutoff_pos + j]] = u + q_j
    end
    w_cap = (Float64(S)^0.75) * mean(w_raw)
    @inbounds for i in 1:S
        w_raw[i] = min(w_raw[i], w_cap)
    end
    w = w_raw ./ sum(w_raw)
    ess = 1.0 / sum(abs2, w)
    return (; weights = w, khat = k_hat, ess)
end

function _psis_backend(backend::Symbol)
    if backend === :builtin
        return (; backend, version = Base.pkgversion(@__MODULE__),
            tail_rule = :min_fifth_three_sqrt, smoother = _builtin_psis_smooth_weights)
    elseif backend === :psisjl
        ext = Base.get_extension(@__MODULE__, :CausalTargetedPSISExt)
        ext === nothing && throw(ArgumentError("load PSIS.jl before selecting psis_backend=:psisjl"))
        return (; backend, version = Base.pkgversion(ext.PSIS),
            tail_rule = :psisjl_default, smoother = ext._run_psis)
    end
    throw(ArgumentError("psis_backend must be :builtin or :psisjl"))
end

function _weighted_quantile(values::AbstractVector{Float64}, weights::AbstractVector{Float64}, q::Float64)
    perm = sortperm(values)
    cum = 0.0
    @inbounds for idx in perm
        cum += weights[idx]
        if cum >= q
            return values[idx]
        end
    end
    return values[perm[end]]
end

"""
Apply PSIS smoothing and operational refinement gates to a `m × S` matrix of
contrast draws using one shared vector of log importance ratios.

Operational gates (plans/cluster-effects-bayesian-inference.md):
1. Finite log ratios, smoothed weights, `khat`, and `ess`.
2. Pareto `khat < khat_max` (default `0.7`).
3. `ess >= ess_min` (default `400.0`).
4. For every non-degenerate contrast (`sd > 0`), `mcse / sd <= mcse_sd_max` (default `0.05`).

Failed gates withhold intervals and covariance (`NaN`, `passed = false`) rather
than silently falling back to raw VI.
"""
function _psis_weighted_summary(draws::AbstractMatrix{Float64},
        log_ratios::AbstractVector{Float64};
        level::Float64 = 0.95, psis_backend::Symbol = :builtin, khat_max::Float64 = 0.7,
        ess_min::Float64 = 400.0, mcse_sd_max::Float64 = 0.05)
    m, S = size(draws)
    S == length(log_ratios) || throw(DimensionMismatch("one log ratio per draw is required"))
    backend = _psis_backend(psis_backend)
    provenance = (; backend = backend.backend, version = backend.version,
        tail_rule = backend.tail_rule, khat_max, ess_min, mcse_sd_max)
    failures = Symbol[]
    if !all(isfinite, log_ratios)
        push!(failures, :nonfinite_log_ratios)
        return (; provenance, passed = false, failures, khat = NaN, ess = NaN,
            mean = fill(NaN, m), sd = fill(NaN, m), mcse = fill(NaN, m),
            lower = fill(NaN, m), upper = fill(NaN, m), covariance = fill(NaN, m, m),
            max_mcse_to_sd = NaN)
    end
    smoothed = backend.smoother(log_ratios)
    w = smoothed.weights
    khat = smoothed.khat
    ess = smoothed.ess
    if !(all(isfinite, w) && isfinite(khat) && isfinite(ess) && sum(w) > 0)
        push!(failures, :nonfinite_psis_weights)
        return (; provenance, passed = false, failures, khat, ess,
            mean = fill(NaN, m), sd = fill(NaN, m), mcse = fill(NaN, m),
            lower = fill(NaN, m), upper = fill(NaN, m), covariance = fill(NaN, m, m),
            max_mcse_to_sd = NaN)
    end
    w = w ./ sum(w)
    sum_w2 = sum(abs2, w)
    denom = max(1.0 - sum_w2, eps(Float64))

    μ = Vector{Float64}(undef, m)
    sd = Vector{Float64}(undef, m)
    mcse = Vector{Float64}(undef, m)
    lower = Vector{Float64}(undef, m)
    upper = Vector{Float64}(undef, m)
    α = (1.0 - level) / 2.0
    max_ratio = 0.0

    for j in 1:m
        vals = view(draws, j, :)
        μj = dot(w, vals)
        μ[j] = μj
        varj = 0.0
        mc_varj = 0.0
        @inbounds for s in 1:S
            d = vals[s] - μj
            ws = w[s]
            varj += ws * d * d
            mc_varj += (ws * ws) * d * d
        end
        sdj = sqrt(max(0.0, varj / denom))
        mcsej = sqrt(max(0.0, mc_varj))
        sd[j] = sdj
        mcse[j] = mcsej
        if sdj > 1e-14
            max_ratio = max(max_ratio, mcsej / sdj)
        end
        lower[j] = _weighted_quantile(vals, w, α)
        upper[j] = _weighted_quantile(vals, w, 1.0 - α)
    end

    cov_mat = zeros(Float64, m, m)
    for j1 in 1:m, j2 in j1:m
        c = 0.0
        @inbounds for s in 1:S
            c += w[s] * (draws[j1, s] - μ[j1]) * (draws[j2, s] - μ[j2])
        end
        cov_mat[j1, j2] = c / denom
        cov_mat[j2, j1] = cov_mat[j1, j2]
    end

    khat < khat_max || push!(failures, :khat_exceeded)
    ess >= ess_min || push!(failures, :ess_below_minimum)
    max_ratio <= mcse_sd_max || push!(failures, :mcse_exceeded)
    passed = isempty(failures)

    if !passed
        return (; provenance, passed = false, failures, khat, ess,
            mean = μ, sd = fill(NaN, m), mcse = fill(NaN, m),
            lower = fill(NaN, m), upper = fill(NaN, m), covariance = fill(NaN, m, m),
            max_mcse_to_sd = max_ratio)
    end
    return (; provenance, passed = true, failures, khat, ess, mean = μ, sd, mcse,
        lower, upper, covariance = Matrix(Symmetric(cov_mat)), max_mcse_to_sd = max_ratio)
end

# ---------------------------------------------------------------------------
# Shared bayesian_policy_contrast input preparation & draw summarisation
# ---------------------------------------------------------------------------

function _is_supported_bayesian_policy(policy)
    return policy isa SmoothBoundedLogitShiftPolicy ||
        policy isa DiscreteTreatmentPolicy ||
        policy isa DynamicThresholdPolicy ||
        (policy isa ShiftPolicy && policy.scale == "multiplicative")
end

function _bayesian_policy_constants(policy, deltas_f::Vector{Float64})
    if policy isa SmoothBoundedLogitShiftPolicy
        return (; kind = :smooth_bounded_logit_shift, lower = policy.lower, upper = policy.upper, deltas = copy(deltas_f))
    elseif policy isa DiscreteTreatmentPolicy
        return (; kind = :discrete, policy = deepcopy(policy), deltas = copy(deltas_f))
    elseif policy isa DynamicThresholdPolicy
        return (; kind = :dynamic_threshold, score_col = policy.score_col,
            treated_value = policy.treated_value, control_value = policy.control_value,
            top_fraction = policy.top_fraction, threshold = policy.threshold,
            higher_is_targeted = policy.higher_is_targeted, deltas = copy(deltas_f))
    else
        return (; kind = :multiplicative_shift, lower_q = policy.lower_q, upper_q = policy.upper_q, deltas = copy(deltas_f))
    end
end

function _build_bayesian_policy_designs(fit, frame::DataFrame, a, discrete_values,
        deltas::Vector{Float64}, policy; target::AbstractDataFrame = frame)
    p = length(fit.posterior_mean)
    categorical_levels = fit.design_metadata.categorical_levels
    X_obs = _bayesian_design(fit.schema, fit.basis, frame, fit.treatment, fit.covariates, a, p;
        categorical_levels)
    m = length(deltas)
    X_policies = Vector{Matrix{Float64}}(undef, m)
    for (j, δ) in enumerate(deltas)
        shifted = if policy isa DiscreteTreatmentPolicy
            discrete_values
        elseif policy isa DynamicThresholdPolicy
            apply_dynamic_threshold_policy(target, a, δ, policy)
        else
            apply_policy_values(Float64.(a), δ, policy)
        end
        X_policies[j] = _bayesian_design(fit.schema, fit.basis, frame, fit.treatment, fit.covariates, shifted, p;
            categorical_levels)
    end
    return (; p, X_obs, X_policies)
end

function _prepare_bayesian_contrast_inputs(fit, target::AbstractDataFrame, policy;
        deltas, n_draws::Integer, level::Real, mc_level::Real,
        weighting::Symbol, cluster::Union{Nothing, Symbol},
        correction::Symbol, check_mc_level::Bool = true)
    _is_supported_bayesian_policy(policy) ||
        throw(ArgumentError("use a fixed-bound smooth policy, multiplicative_shift_policy, DynamicThresholdPolicy, or DiscreteTreatmentPolicy; clamped additive ShiftPolicy is unsupported"))
    correction in (:none, :psis) || throw(ArgumentError("correction must be :none or :psis"))
    n_draws >= 2 || throw(ArgumentError("n_draws must be at least 2"))
    isfinite(level) && 0 < level < 1 || throw(ArgumentError("level must lie strictly between zero and one"))
    if check_mc_level
        isfinite(mc_level) && 0 < mc_level < 1 ||
            throw(ArgumentError("mc_level must lie strictly between zero and one"))
    end
    deltas_f = Float64.(collect(deltas))
    !isempty(deltas_f) && all(isfinite, deltas_f) ||
        throw(ArgumentError("deltas must be non-empty and finite"))

    frame = _bayesian_predictor_frame(target, fit.treatment, fit.covariates)
    n_target = nrow(frame)
    n_target > 0 || throw(ArgumentError("target cohort must contain at least one row"))
    w = _target_row_weights(target, weighting, cluster)

    enc_frame = fit.basis === nothing ? _encode_bayesian_frame(frame) : frame
    a = enc_frame[!, fit.treatment]
    W_cov = transform_covariates(fit.covariate_schema, enc_frame)
    discrete_values = policy isa DiscreteTreatmentPolicy ?
        _bayesian_discrete_values(a, W_cov, policy, fit.design_metadata.treatment_levels) : nothing
    designs = _build_bayesian_policy_designs(fit, frame, a, discrete_values, deltas_f, policy; target)
    policy_constants = _bayesian_policy_constants(policy, deltas_f)
    return (; deltas = deltas_f, m = length(deltas_f), frame, n_target, w, a,
        discrete_values, p = designs.p, X_obs = designs.X_obs, X_policies = designs.X_policies,
        policy_constants)
end

function _summarise_mc_draws(draws::AbstractMatrix{Float64}, level::Float64)
    m, S = size(draws)
    α = (1.0 - level) / 2.0
    μ = vec(mean(draws; dims = 2))
    sd = [std(view(draws, j, :)) for j in 1:m]
    mcse = sd ./ sqrt(S)
    cov_mat = Matrix(Symmetric(cov(draws; dims = 2)))
    lower = [quantile(view(draws, j, :), α) for j in 1:m]
    upper = [quantile(view(draws, j, :), 1.0 - α) for j in 1:m]
    return (; mean = μ, sd, covariance = cov_mat, lower, upper, mcse)
end

function _unavailable_bayesian_contrast(μ_pt::Vector{Float64};
        deltas::Vector{Float64}, fit_metadata::NamedTuple, design_metadata::NamedTuple,
        target_kind::Symbol, weighting::Symbol, n_target::Int,
        level::Float64, mc_level::Float64, n_draws::Int,
        correction::Symbol, policy_constants::NamedTuple,
        extra_fields::NamedTuple = NamedTuple())
    m = length(deltas)
    nan_vec = fill(NaN, m)
    nan_mat = fill(NaN, m, m)
    metadata = (; fit_metadata..., functional = :policy_vs_observed,
        factual_reference = :observed, target = target_kind, weighting, n_target,
        level, mc_level, n_draws, correction,
        uncertainty = :unavailable, intervals = :unavailable,
        intervals_available = false, policy_constants, design = design_metadata)
    return merge(
        (; deltas, mean = μ_pt, sd = nan_vec, covariance = nan_mat,
            lower = nan_vec, upper = nan_vec, mcse = nan_vec),
        extra_fields,
        (; metadata),
    )
end

function _summarise_bayesian_contrast_draws(contrast_draws::Matrix{Float64};
        deltas::Vector{Float64}, level::Float64, mc_level::Float64,
        S::Int, correction::Symbol, psis_backend::Symbol = :builtin, log_ratios::Union{Nothing, Vector{Float64}} = nothing,
        fit_metadata::NamedTuple, design_metadata::NamedTuple,
        target_kind::Symbol, weighting::Symbol, n_target::Int,
        policy_constants::NamedTuple, vi_uncertainty::Symbol,
        extra_fields::NamedTuple = NamedTuple())
    if correction === :psis
        psis_res = _psis_weighted_summary(contrast_draws, log_ratios; level, psis_backend)
        psis_diagnostics = (; psis_res.provenance..., passed = psis_res.passed, failures = psis_res.failures,
            khat = psis_res.khat, ess = psis_res.ess, max_mcse_to_sd = psis_res.max_mcse_to_sd)
        metadata = (; fit_metadata..., functional = :policy_vs_observed,
            factual_reference = :observed, target = target_kind, weighting, n_target,
            level, mc_level, n_draws = S, correction,
            uncertainty = psis_res.passed ? :psis_refined_moments : :unavailable,
            intervals = psis_res.passed ? :pointwise : :unavailable,
            intervals_available = psis_res.passed, psis_diagnostics,
            policy_constants, design = design_metadata)
        return merge(
            (; deltas, mean = psis_res.mean, sd = psis_res.sd,
                covariance = psis_res.covariance, lower = psis_res.lower,
                upper = psis_res.upper, mcse = psis_res.mcse),
            extra_fields,
            (; metadata),
        )
    end
    mc = _summarise_mc_draws(contrast_draws, level)
    metadata = (; fit_metadata..., functional = :policy_vs_observed,
        factual_reference = :observed, target = target_kind, weighting, n_target,
        level, mc_level, n_draws = S, correction,
        uncertainty = vi_uncertainty, intervals = :pointwise,
        intervals_available = true, policy_constants, design = design_metadata)
    return merge(
        (; deltas, mean = mc.mean, sd = mc.sd, covariance = mc.covariance,
            lower = mc.lower, upper = mc.upper, mcse = mc.mcse),
        extra_fields,
        (; metadata),
    )
end

# ---------------------------------------------------------------------------
# Exposure / effort offset resolution for hierarchical count & hurdle models
# ---------------------------------------------------------------------------

function _resolve_fit_offset(data::AbstractDataFrame, observed::Vector{Int},
        offset::Union{Nothing, Symbol, AbstractVector{<:Real}},
        outcome::Symbol, treatment::Symbol, covariates::Vector{Symbol}, cluster::Symbol)
    n_obs = length(observed)
    if offset === nothing
        return (; values = zeros(Float64, n_obs), column = nothing, source = :none)
    elseif offset isa Symbol
        offset ∉ [outcome; treatment; cluster; covariates] || throw(ArgumentError(
            "offset column :$offset must be distinct from outcome, treatment, cluster, and covariates"))
        _validate_requested_columns(data, [offset])
        col_obs = data[observed, offset]
        any(ismissing, col_obs) && throw(ArgumentError(
            "offset column :$offset contains missing values on observed rows"))
        vals = Vector{Float64}(undef, n_obs)
        @inbounds for i in 1:n_obs
            v = col_obs[i]
            (v isa Real && isfinite(v)) || throw(ArgumentError(
                "offset column :$offset must contain finite real values"))
            vals[i] = Float64(v)
        end
        return (; values = vals, column = offset, source = :column)
    else
        n_data = nrow(data)
        vals_raw = if length(offset) == n_data
            offset[observed]
        elseif length(offset) == n_obs
            offset
        else
            throw(DimensionMismatch(
                "offset vector length $(length(offset)) must match data rows ($n_data) or observed rows ($n_obs)"))
        end
        vals = Vector{Float64}(undef, n_obs)
        @inbounds for i in 1:n_obs
            v = vals_raw[i]
            isfinite(v) || throw(ArgumentError("offset vector must contain finite values"))
            vals[i] = Float64(v)
        end
        return (; values = vals, column = nothing, source = :vector)
    end
end

function _resolve_contrast_offset(fit_offset::Union{Nothing, Symbol}, target::AbstractDataFrame,
        offset::Union{Nothing, Real, Symbol, AbstractVector{<:Real}})
    n_target = nrow(target)
    if offset === nothing
        if fit_offset isa Symbol && hasproperty(target, fit_offset)
            col = target[!, fit_offset]
            any(ismissing, col) && throw(ArgumentError(
                "target offset column :$fit_offset contains missing values"))
            vals = Vector{Float64}(undef, n_target)
            @inbounds for i in 1:n_target
                v = col[i]
                (v isa Real && isfinite(v)) || throw(ArgumentError(
                    "target offset column :$fit_offset must contain finite real values"))
                vals[i] = Float64(v)
            end
            return (; values = vals, mode = :target_column, column = fit_offset)
        end
        return (; values = zeros(Float64, n_target), mode = :zero, column = nothing)
    elseif offset isa Real
        isfinite(offset) || throw(ArgumentError("offset scalar must be finite"))
        val = Float64(offset)
        return (; values = fill(val, n_target), mode = val == 0.0 ? :zero : :constant, column = nothing)
    elseif offset === :empirical
        fit_offset isa Symbol || throw(ArgumentError(
            "offset = :empirical requires the model to have been fitted with a column offset"))
        _validate_requested_columns(target, [fit_offset])
        col = target[!, fit_offset]
        any(ismissing, col) && throw(ArgumentError(
            "target offset column :$fit_offset contains missing values"))
        vals = Vector{Float64}(undef, n_target)
        @inbounds for i in 1:n_target
            v = col[i]
            (v isa Real && isfinite(v)) || throw(ArgumentError(
                "target offset column :$fit_offset must contain finite real values"))
            vals[i] = Float64(v)
        end
        return (; values = vals, mode = :empirical, column = fit_offset)
    elseif offset isa Symbol
        _validate_requested_columns(target, [offset])
        col = target[!, offset]
        any(ismissing, col) && throw(ArgumentError(
            "target offset column :$offset contains missing values"))
        vals = Vector{Float64}(undef, n_target)
        @inbounds for i in 1:n_target
            v = col[i]
            (v isa Real && isfinite(v)) || throw(ArgumentError(
                "target offset column :$offset must contain finite real values"))
            vals[i] = Float64(v)
        end
        return (; values = vals, mode = :target_column, column = offset)
    else
        length(offset) == n_target || throw(DimensionMismatch(
            "offset vector length $(length(offset)) must match target rows ($n_target)"))
        vals = Vector{Float64}(undef, n_target)
        @inbounds for i in 1:n_target
            v = offset[i]
            isfinite(v) || throw(ArgumentError("offset vector must contain finite values"))
            vals[i] = Float64(v)
        end
        return (; values = vals, mode = :vector, column = nothing)
    end
end

# ---------------------------------------------------------------------------
# Posterior predictive checks (shared random-effect & summary helpers)
# ---------------------------------------------------------------------------

function _sample_cluster_effects_for_data(
        block_state::HierarchicalGaussianBlockState,
        fitted_levels::AbstractVector,
        data::AbstractDataFrame,
        cluster_col::Symbol,
        beta_draws::Matrix{Float64},
        σ2_b_draws::Vector{Float64},
        rng::AbstractRNG)
    n = nrow(data)
    S = size(beta_draws, 2)
    b_mat = Matrix{Float64}(undef, n, S)
    if hasproperty(data, cluster_col)
        cids = data[!, cluster_col]
        any(ismissing, cids) && throw(ArgumentError(
            "cluster column :$cluster_col must not contain missing values"))
        level_map = Dict{Any, Int}()
        for (idx, lvl) in enumerate(fitted_levels)
            level_map[lvl] = idx
        end
        rows_by_c = Dict{Any, Vector{Int}}()
        for i in 1:n
            push!(get!(rows_by_c, cids[i], Int[]), i)
        end
        has_re = isfinite(block_state.cluster_precision)
        # E[b | β] = E[b] + Cov(b, β) * precision(β) * (β - E[β]).
        # The stored Cholesky factors the precision, not the covariance.
        U = block_state.beta_precision_chol.U
        B_cond = has_re && !isempty(fitted_levels) ?
            U' * (U * block_state.beta_cluster_cov) :
            zeros(Float64, size(beta_draws, 1), 0)
        Δβ = beta_draws .- block_state.beta_mean
        for (c, rows) in rows_by_c
            k = get(level_map, c, 0)
            if k > 0 && has_re
                cond_shift = vec(view(B_cond, :, k)' * Δβ)
                mk = block_state.cluster_mean[k]
                sd_k = sqrt(max(0.0, block_state.cluster_cond_var[k]))
                @inbounds for s in 1:S
                    b_cs = mk + cond_shift[s] + sd_k * randn(rng)
                    for i in rows
                        b_mat[i, s] = b_cs
                    end
                end
            else
                @inbounds for s in 1:S
                    b_cs = sqrt(max(0.0, σ2_b_draws[s])) * randn(rng)
                    for i in rows
                        b_mat[i, s] = b_cs
                    end
                end
            end
        end
    else
        @inbounds for s in 1:S
            sd_b = sqrt(max(0.0, σ2_b_draws[s]))
            for i in 1:n
                b_mat[i, s] = sd_b * randn(rng)
            end
        end
    end
    return b_mat
end

@inline function _rand_zt_poisson(rng::AbstractRNG, μ::Float64)
    if μ >= 0.1
        while true
            y = rand(rng, Poisson(μ))
            y > 0 && return Float64(y)
        end
    end
    e_m = exp(-μ)
    one_m = max(-expm1(-μ), 1e-15)
    p = (μ * e_m) / one_m
    u = rand(rng)
    cdf_acc = p
    k = 1
    while u > cdf_acc && k < 1000
        k += 1
        p *= μ / k
        cdf_acc += p
    end
    return Float64(k)
end

@inline function _rand_zt_nb2(rng::AbstractRNG, θ::Float64, μ::Float64)
    s = θ + μ
    log_p0 = θ * (log(θ) - log(s))
    p0 = exp(log_p0)
    if p0 <= 0.95
        p_nb = θ / s
        while true
            y = rand(rng, NegativeBinomial(θ, p_nb))
            y > 0 && return Float64(y)
        end
    end
    one_m = max(-expm1(log_p0), 1e-15)
    q = μ / s
    p = (p0 * θ * q) / one_m
    u = rand(rng)
    cdf_acc = p
    k = 1
    while u > cdf_acc && k < 10_000
        k += 1
        p *= ((θ + k - 1.0) / k) * q
        cdf_acc += p
    end
    return Float64(k)
end

function _posterior_predictive_summary(draws::Matrix{Float64}, data::AbstractDataFrame,
        outcome::Symbol)
    n, S = size(draws)
    draw_means = [mean(view(draws, :, s)) for s in 1:S]
    draw_zeros = [mean(==(0.0), view(draws, :, s)) for s in 1:S]
    q_probs = (0.05, 0.25, 0.50, 0.75, 0.95, 0.99)
    q_names = (:q05, :q25, :q50, :q75, :q95, :q99)
    q_mat = Matrix{Float64}(undef, length(q_probs), S)
    for s in 1:S
        qs = quantile(view(draws, :, s), collect(q_probs))
        @inbounds for k in eachindex(q_probs)
            q_mat[k, s] = qs[k]
        end
    end
    pred_quantiles = NamedTuple{q_names}(Tuple(mean(view(q_mat, k, :)) for k in eachindex(q_probs)))
    pred_q_lo = NamedTuple{q_names}(Tuple(quantile(view(q_mat, k, :), 0.025) for k in eachindex(q_probs)))
    pred_q_hi = NamedTuple{q_names}(Tuple(quantile(view(q_mat, k, :), 0.975) for k in eachindex(q_probs)))

    y_obs = Float64[]
    if hasproperty(data, outcome)
        for v in data[!, outcome]
            if !ismissing(v) && v isa Real && isfinite(v)
                push!(y_obs, Float64(v))
            end
        end
    end
    has_obs = !isempty(y_obs)
    obs_mean = has_obs ? mean(y_obs) : NaN
    obs_zero_rate = has_obs ? mean(==(0.0), y_obs) : NaN
    obs_quantiles = has_obs ?
        NamedTuple{q_names}(Tuple(quantile(y_obs, collect(q_probs)))) :
        NamedTuple{q_names}(ntuple(_ -> NaN, length(q_probs)))
    mean_ppp = has_obs ? mean(>=(obs_mean), draw_means) : NaN
    zero_rate_ppp = has_obs ? mean(>=(obs_zero_rate), draw_zeros) : NaN

    return (;
        n_obs = n,
        n_observed = length(y_obs),
        n_draws = S,
        observed_mean = obs_mean,
        predicted_mean = mean(draw_means),
        predicted_mean_sd = S > 1 ? std(draw_means) : 0.0,
        predicted_mean_lower = quantile(draw_means, 0.025),
        predicted_mean_upper = quantile(draw_means, 0.975),
        observed_zero_rate = obs_zero_rate,
        predicted_zero_rate = mean(draw_zeros),
        predicted_zero_rate_sd = S > 1 ? std(draw_zeros) : 0.0,
        predicted_zero_rate_lower = quantile(draw_zeros, 0.025),
        predicted_zero_rate_upper = quantile(draw_zeros, 0.975),
        quantile_probs = collect(q_probs),
        observed_quantiles = obs_quantiles,
        predicted_quantiles = pred_quantiles,
        predicted_quantile_lower = pred_q_lo,
        predicted_quantile_upper = pred_q_hi,
        mean_ppp,
        zero_rate_ppp,
    )
end
