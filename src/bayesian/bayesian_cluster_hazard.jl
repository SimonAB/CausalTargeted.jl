# SPDX-License-Identifier: MIT
# Issue #54: Parametric/Bayesian cluster-level discrete-time hazard and
# saturating rebound estimators for irregular panels.

"""
    BayesianClusterHazardFit

Hierarchical Bayesian cluster discrete-time / interval-censored hazard fit with
`(1 | cluster)` random intercepts, obtained by numerical Gauss–Hermite marginal
integration over cluster random effects and Laplace approximation over global
parameters ``(\\beta, \\log \\sigma_b)``.
"""
struct BayesianClusterHazardFit
    event::Symbol
    treatment::Symbol
    covariates::Vector{Symbol}
    cluster::Symbol
    elapsed_col::Union{Nothing, Symbol}
    link::Symbol
    param_names::Vector{Symbol}
    posterior_mean::Vector{Float64}       # [β..., log_σ_b]
    posterior_covariance::Matrix{Float64} # (p+1) × (p+1)
    beta_mean::Vector{Float64}
    beta_covariance::Matrix{Float64}
    sigma_b_mode::Float64
    treatment_levels::Vector{Any}
    status::Symbol
    metadata::NamedTuple
end

@inline function _hazard_invlink(η::Float64, link::Symbol)
    if link === :cloglog
        e = exp(clamp(η, -30.0, 30.0))
        return clamp(-expm1(-e), 1e-12, 1.0 - 1e-12)
    else
        return clamp(_cl_logistic(η), 1e-12, 1.0 - 1e-12)
    end
end

# Conditional survival for a constant hazard. Integrate over sites only
# after multiplying interval survival probabilities.
@inline function _interval_survival(η::Float64, t::Float64, link::Symbol)
    log_surv = link === :logit ? _cl_log_logistic(-η) : -exp(clamp(η, -30.0, 30.0))
    return exp(t * log_surv)
end

function _build_simple_arm_design(
    df::AbstractDataFrame,
    treatment::Symbol,
    covariates::Vector{Symbol},
    levels_ref::AbstractVector,
)
    n = nrow(df)
    is_cat = !(eltype(skipmissing(df[!, treatment])) <: Real) || length(levels_ref) > 2
    n_arm_cols = is_cat ? max(0, length(levels_ref) - 1) : 1
    p = 1 + n_arm_cols + length(covariates)
    X = Matrix{Float64}(undef, n, p)
    X[:, 1] .= 1.0
    names = Symbol[:intercept]
    if is_cat
        for j in 2:length(levels_ref)
            lv = string(levels_ref[j])
            push!(names, Symbol(string(treatment), "_", lv))
            @inbounds for i in 1:n
                X[i, j] = string(df[i, treatment]) == lv ? 1.0 : 0.0
            end
        end
    else
        push!(names, treatment)
        @inbounds for i in 1:n
            X[i, 2] = Float64(df[i, treatment])
        end
    end
    col_offset = 1 + n_arm_cols
    for (k, c) in enumerate(covariates)
        push!(names, c)
        @inbounds for i in 1:n
            X[i, col_offset + k] = Float64(df[i, c])
        end
    end
    return X, names, is_cat
end

function _central_grad_hess(f::Function, x::Vector{Float64}; h::Float64 = 1e-4)
    d = length(x)
    g = zeros(Float64, d)
    H = zeros(Float64, d, d)
    fx = f(x)
    xp = copy(x)
    xm = copy(x)
    for i in 1:d
        hi = h * max(1.0, abs(x[i]))
        xp[i] = x[i] + hi
        xm[i] = x[i] - hi
        fp = f(xp)
        fm = f(xm)
        g[i] = (fp - fm) / (2.0 * hi)
        H[i, i] = (fp - 2.0 * fx + fm) / (hi * hi)
        xp[i] = x[i]
        xm[i] = x[i]
    end
    xpp = copy(x); xpm = copy(x); xmp = copy(x); xmm = copy(x)
    for i in 1:d
        hi = h * max(1.0, abs(x[i]))
        for j in (i + 1):d
            hj = h * max(1.0, abs(x[j]))
            xpp[i] = x[i] + hi; xpp[j] = x[j] + hj
            xpm[i] = x[i] + hi; xpm[j] = x[j] - hj
            xmp[i] = x[i] - hi; xmp[j] = x[j] + hj
            xmm[i] = x[i] - hi; xmm[j] = x[j] - hj
            hij = (f(xpp) - f(xpm) - f(xmp) + f(xmm)) / (4.0 * hi * hj)
            H[i, j] = hij
            H[j, i] = hij
            xpp[i] = x[i]; xpp[j] = x[j]
            xpm[i] = x[i]; xpm[j] = x[j]
            xmp[i] = x[i]; xmp[j] = x[j]
            xmm[i] = x[i]; xmm[j] = x[j]
        end
    end
    return fx, g, H
end

function _laplace_map_newton(
    neglogpost::Function,
    x0::Vector{Float64};
    maxiter::Int = 100,
    tol::Float64 = 1e-6,
)
    maxiter > 0 && isfinite(tol) && tol > 0 ||
        throw(ArgumentError("maxiter and tol must be positive and finite"))
    x = copy(x0)
    d = length(x)
    converged = false
    fx = neglogpost(x)
    g = zeros(Float64, d)
    H = Matrix{Float64}(I, d, d)
    for _ in 1:maxiter
        fx, g, H = _central_grad_hess(neglogpost, x)
        if !all(isfinite, g) || !all(isfinite, H)
            break
        end
        if maximum(abs, g) < tol
            converged = true
            break
        end
        # Regularise Hessian to be positive definite and cap step size
        Hs = Symmetric(0.5 .* (H .+ H'))
        eig = eigen(Hs)
        min_ev = minimum(eig.values)
        H_pd = min_ev > 1e-4 ? Matrix(Hs) : Matrix(Hs) + (1e-2 - min_ev) * Matrix{Float64}(I, d, d)
        step = -(H_pd \ g)
        if dot(g, step) >= 0.0
            step = -g
        end
        snorm = norm(step)
        if snorm > 2.0
            step .*= 2.0 / snorm
        end
        # Backtracking line search (with negative-gradient fallback)
        α = 1.0
        accepted = false
        while α >= 1e-8
            x_new = x .+ α .* step
            f_new = neglogpost(x_new)
            if isfinite(f_new) && f_new < fx
                x = x_new
                fx = f_new
                accepted = true
                break
            end
            α *= 0.5
        end
        if !accepted
            g_dir = -g ./ max(norm(g), 1.0)
            α = 0.5
            while α >= 1e-8
                x_new = x .+ α .* g_dir
                f_new = neglogpost(x_new)
                if isfinite(f_new) && f_new < fx
                    x = x_new
                    fx = f_new
                    accepted = true
                    break
                end
                α *= 0.5
            end
            !accepted && break
            step = g_dir
        end
        if maximum(abs, α .* step) < tol
            converged = true
            break
        end
    end
    fx, g, H = _central_grad_hess(neglogpost, x)
    Hs = Symmetric(0.5 .* (H .+ H'))
    # A shifted Hessian can guide the search, but cannot justify posterior intervals.
    grad_norm = maximum(abs, g)
    λ = all(isfinite, H) ? eigvals(Hs) : [NaN]
    min_ev, max_ev = extrema(λ)
    curvature_ok = min_ev > max(1e-8, eps(Float64) * max_ev * d)
    converged &= isfinite(fx) && curvature_ok && grad_norm <= max(10tol, sqrt(eps(Float64)))
    covariance = converged ? Matrix(inv(cholesky(Hs))) : fill(NaN, d, d)
    return (; mode = x, covariance, converged, neglogpost = fx, grad_norm,
        hessian_min = min_ev, hessian_condition = curvature_ok ? max_ev / min_ev : Inf)
end

"""
    fit_bayesian_cluster_hazard(data, event_col, treatment, covariates = Symbol[];
        cluster, elapsed_col = nothing, link = :cloglog,
        prior_sd = 2.5, cluster_sd_prior = 1.0,
        maxiter = 100, tol = 1e-6, quadrature_order = 15) -> BayesianClusterHazardFit

Fit a hierarchical Bayesian cluster discrete-time / interval-censored hazard
model with `(1 | cluster)` random intercepts on regular or irregular-capture
panels (`elapsed_col` adds ``\\log(\\Delta t_i)`` exposure offset under
`link = :cloglog`, giving the exact proportional-hazards interval-censored
event probability ``1 - \\exp(-\\Delta t_i \\exp(\\eta_i + b_g))``).
"""
function fit_bayesian_cluster_hazard(
    data::AbstractDataFrame,
    event_col::Symbol,
    treatment::Symbol,
    covariates::AbstractVector{Symbol} = Symbol[];
    cluster::Symbol,
    elapsed_col::Union{Nothing, Symbol} = nothing,
    link::Symbol = :cloglog,
    prior_sd::Real = 2.5,
    cluster_sd_prior::Real = 1.0,
    quadrature_order::Int = 15,
    maxiter::Integer = 100,
    tol::Real = 1e-6,
)
    link in (:cloglog, :logit) || throw(ArgumentError("link must be :cloglog or :logit; got :$link"))
    link === :logit && elapsed_col !== nothing &&
        throw(ArgumentError("logit models use equal discrete intervals. Use :cloglog for an elapsed-time offset"))
    all(x -> isfinite(x) && x > 0, (prior_sd, cluster_sd_prior)) ||
        throw(ArgumentError("prior scales must be positive and finite"))
    covs = collect(Symbol, covariates)
    req = vcat([event_col, treatment, cluster], covs)
    elapsed_col !== nothing && push!(req, elapsed_col)
    for c in req
        hasproperty(data, c) || throw(ArgumentError("data missing column :$c"))
    end
    df = dropmissing(data[:, unique(req)])
    n = nrow(df)
    n >= 4 || throw(ArgumentError("need at least 4 complete rows; got $n"))

    y = Float64.(df[!, event_col])
    all(v -> v == 0.0 || v == 1.0, y) ||
        throw(ArgumentError("event column :$event_col must be binary (0/1)"))
    log_dt = if elapsed_col === nothing
        zeros(Float64, n)
    else
        dt = Float64.(df[!, elapsed_col])
        all(v -> isfinite(v) && v > 0.0, dt) ||
            throw(ArgumentError("elapsed_col :$elapsed_col must be strictly positive and finite"))
        log.(dt)
    end

    obs_levels = sort(unique(collect(df[!, treatment])); by = string)
    length(obs_levels) >= 2 || throw(ArgumentError("at least two treatment arms are required"))
    X, x_names, is_cat = _build_simple_arm_design(df, treatment, covs, obs_levels)
    all(isfinite, X) || throw(ArgumentError("hazard predictors must be finite"))
    p = size(X, 2)

    _, _, cl_rows = _cluster_rows(df[!, cluster])
    K = length(cl_rows)
    gh_x, gh_w, log_gh_w = _standard_normal_gh(quadrature_order)
    η = Vector{Float64}(undef, n)
    lqs = similar(gh_x)

    inv_pvar = 1.0 / (Float64(prior_sd)^2)
    inv_svar = 1.0 / (Float64(cluster_sd_prior)^2)

    function neglogpost(θ::Vector{Float64})
        β = view(θ, 1:p)
        log_σb = clamp(θ[p + 1], -8.0, 4.0)
        σb = exp(log_σb)
        mul!(η, X, β)
        η .+= log_dt
        ll = 0.0
        @inbounds for g in 1:K
            rows_g = cl_rows[g]
            max_lq = -Inf
            for q in eachindex(gh_x)
                b = σb * gh_x[q]
                acc = log_gh_w[q]
                for i in rows_g
                    pr = _hazard_invlink(η[i] + b, link)
                    acc += y[i] == 1.0 ? log(pr) : log1p(-pr)
                end
                lqs[q] = acc
                acc > max_lq && (max_lq = acc)
            end
            s = 0.0
            for q in eachindex(lqs)
                s += exp(lqs[q] - max_lq)
            end
            ll += max_lq + log(max(s, 1e-300))
        end
        # Weakly informative Gaussian prior on β and half-normal on σb (with Jacobian +log_σb)
        lp_β = -0.5 * inv_pvar * sum(abs2, β)
        lp_σ = -0.5 * inv_svar * (σb^2) + log_σb
        return -(ll + lp_β + lp_σ)
    end

    p_emp = clamp(mean(y), 0.02, 0.98)
    x0 = zeros(Float64, p + 1)
    x0[1] = link === :cloglog ? log(-log1p(-p_emp)) - mean(log_dt) : log(p_emp / (1.0 - p_emp))
    x0[p + 1] = log(0.3)

    opt = _laplace_map_newton(neglogpost, x0; maxiter = Int(maxiter), tol = Float64(tol))
    param_names = vcat(x_names, [:log_sigma_b])
    status = opt.converged ? :converged : :not_converged
    return BayesianClusterHazardFit(
        event_col, treatment, covs, cluster, elapsed_col, link,
        param_names,
        opt.mode,
        opt.covariance,
        opt.mode[1:p],
        opt.covariance[1:p, 1:p],
        exp(opt.mode[p + 1]),
        obs_levels,
        status,
        (; n_obs = n, n_clusters = K, n_events = Int(sum(y)),
           grad_norm = opt.grad_norm, link, quadrature_order, categorical = is_cat,
           hessian_min = opt.hessian_min, hessian_condition = opt.hessian_condition),
    )
end

"""
    bayesian_hazard_survival_contrast(fit::BayesianClusterHazardFit, target, times;
        reference, arms = nothing, n_draws = 1000, level = 0.95,
        rng = Random.default_rng(), marginalize_random_effects = true)

Evaluate marginal survival probabilities ``S_a(t)`` over a time grid `times`
under each arm and return cross-arm survival contrasts ``S_a(t) - S_{\\text{ref}}(t)``
with credible intervals and directional posterior probabilities.
For logit fits, times count whole equal intervals and covariates remain constant
over those intervals. For complementary log-log fits, times use the same unit
as the elapsed-time offset. A site effect is shared over the survival horizon.
"""
function bayesian_hazard_survival_contrast(
    fit::BayesianClusterHazardFit,
    target::AbstractDataFrame,
    times::AbstractVector{<:Real};
    reference,
    arms = nothing,
    n_draws::Integer = 1000,
    level::Real = 0.95,
    rng::AbstractRNG = Random.default_rng(),
    marginalize_random_effects::Bool = true,
)
    fit.status === :converged || throw(ArgumentError("survival contrasts require a converged hazard fit"))
    nrow(target) > 0 || throw(ArgumentError("target must contain at least one row"))
    t_grid = Float64.(collect(times))
    fit.link === :logit && !all(isinteger, t_grid) &&
        throw(ArgumentError("logit survival requires whole numbers of intervals"))
    !isempty(t_grid) && all(t -> isfinite(t) && t >= 0.0, t_grid) ||
        throw(ArgumentError("times must be non-empty, finite, and >= 0"))
    S = Int(n_draws)
    S >= 10 || throw(ArgumentError("n_draws must be >= 10"))
    lvl = Float64(level)
    0.0 < lvl < 1.0 || throw(ArgumentError("level must be in (0, 1)"))

    # Resolve to fitted levels before constructing columns. An unknown label
    # would otherwise silently get all zeros, the coding for the reference.
    function resolve_arm(a)
        i = findfirst(x -> isequal(a, x), fit.treatment_levels)
        i === nothing && (i = findfirst(x -> string(x) == string(a), fit.treatment_levels))
        i === nothing && throw(ArgumentError("unknown treatment arm $a"))
        return fit.treatment_levels[i]
    end
    reference = resolve_arm(reference)
    arm_list = arms === nothing ? [a for a in fit.treatment_levels if !isequal(a, reference)] :
        [resolve_arm(a) for a in arms]
    all_arms = [reference; arm_list]
    !isempty(arm_list) && allunique(string.(all_arms)) ||
        throw(ArgumentError("specify distinct non-reference treatment arms"))
    T = length(t_grid)
    p = length(fit.beta_mean)
    n_t = nrow(target)
    X = ones(n_t, p)
    for (k, c) in enumerate(fit.covariates)
        X[:, p - length(fit.covariates) + k] .= target[!, c]
    end
    all(isfinite, X) || throw(ArgumentError("target predictors must be finite"))
    η = Vector{Float64}(undef, n_t)

    L_post = cholesky(Symmetric(fit.posterior_covariance)).L
    θ_draws = fit.posterior_mean .+ L_post * randn(rng, p + 1, S)
    gh_x, gh_w = _standard_normal_gh(fit.metadata.quadrature_order)

    surv_draws = Dict{Symbol, Matrix{Float64}}()
    for a in all_arms
        mat = Matrix{Float64}(undef, T, S)
        if fit.metadata.categorical
            for j in 2:length(fit.treatment_levels)
                X[:, j] .= isequal(a, fit.treatment_levels[j])
            end
        else
            X[:, 2] .= Float64(a)
        end
        for s in 1:S
            βs = view(θ_draws, 1:p, s)
            σb = marginalize_random_effects ? exp(clamp(θ_draws[p + 1, s], -8.0, 4.0)) : 0.0
            mul!(η, X, βs)
            for (ti, tval) in enumerate(t_grid)
                if tval == 0.0
                    mat[ti, s] = 1.0
                    continue
                end
                acc_i = 0.0
                for i in 1:n_t
                    if σb > 0.0
                        acc_q = 0.0
                        for q in eachindex(gh_x)
                            acc_q += gh_w[q] * _interval_survival(η[i] + σb * gh_x[q], tval, fit.link)
                        end
                        acc_i += acc_q
                    else
                        acc_i += _interval_survival(η[i], tval, fit.link)
                    end
                end
                mat[ti, s] = acc_i / n_t
            end
        end
        surv_draws[Symbol(string(a))] = mat
    end

    α = (1.0 - lvl) / 2.0
    ref_key = Symbol(string(reference))
    ref_mat = surv_draws[ref_key]
    survival = Dict{Symbol, NamedTuple}()
    for a in all_arms
        k = Symbol(string(a))
        sm = _summarise_mc_draws(surv_draws[k], lvl)
        survival[k] = (; mean = sm.mean, sd = sm.sd, lower = sm.lower, upper = sm.upper)
    end
    contrasts = Dict{Symbol, NamedTuple}()
    for a in arm_list
        k = Symbol(string(a))
        c_key = Symbol(string(a), "_vs_", string(reference))
        D = surv_draws[k] .- ref_mat
        sm = _summarise_mc_draws(D, lvl)
        prob_lt = [mean(view(D, ti, :) .< 0.0) for ti in 1:T]
        prob_gt = [mean(view(D, ti, :) .> 0.0) for ti in 1:T]
        contrasts[c_key] = (;
            mean = sm.mean, sd = sm.sd, lower = sm.lower, upper = sm.upper,
            prob_lt = prob_lt, prob_gt = prob_gt,
        )
    end

    return (;
        times = t_grid,
        reference = reference,
        arms = arm_list,
        survival = survival,
        contrasts = contrasts,
        metadata = (; fit.metadata..., n_draws = S, level = lvl),
    )
end

"""
    BayesianSaturatingReboundFit

Hierarchical Bayesian saturating rebound model
``y_{gi} = K_{a(gi)} (1 - \\exp(-k_{a(gi)} t_{gi})) + b_g + \\varepsilon_{gi}``
with analytical Gaussian cluster marginalisation over ``b_g \\sim \\mathcal{N}(0, \\sigma_b^2)``
and Laplace posterior over ``(\\log K_a, \\log k_a, \\log \\sigma_b, \\log \\sigma_\\varepsilon)``.
"""
struct BayesianSaturatingReboundFit
    outcome::Symbol
    treatment::Symbol
    time_col::Symbol
    cluster::Symbol
    arms::Vector{Any}
    posterior_mean::Vector{Float64}
    posterior_covariance::Matrix{Float64}
    K_mode::Vector{Float64}
    rate_mode::Vector{Float64}
    half_time_mode::Vector{Float64}
    sigma_b_mode::Float64
    sigma_eps_mode::Float64
    status::Symbol
    metadata::NamedTuple
end

"""
    fit_bayesian_saturating_rebound(data, outcome, treatment, time_col;
        cluster, prior_sd = 3.0, maxiter = 150, tol = 1e-6) -> BayesianSaturatingReboundFit

Fit an arm-specific saturating rebound curve ``\\mu_a(t) = K_a (1 - e^{-k_a t})``
with `(1 | cluster)` random intercepts for irregular post-treatment panels.
"""
function fit_bayesian_saturating_rebound(
    data::AbstractDataFrame,
    outcome::Symbol,
    treatment::Symbol,
    time_col::Symbol;
    cluster::Symbol,
    prior_sd::Real = 3.0,
    maxiter::Integer = 150,
    tol::Real = 1e-6,
)
    for c in (outcome, treatment, time_col, cluster)
        hasproperty(data, c) || throw(ArgumentError("data missing column :$c"))
    end
    df = dropmissing(data[:, unique([outcome, treatment, time_col, cluster])])
    n = nrow(df)
    n >= 6 || throw(ArgumentError("need at least 6 complete rows; got $n"))

    y = Float64.(df[!, outcome])
    t = Float64.(df[!, time_col])
    all(v -> isfinite(v) && v >= 0.0, t) ||
        throw(ArgumentError("time_col :$time_col must be finite and >= 0"))

    arms = sort(unique(collect(df[!, treatment])); by = string)
    M = length(arms)
    arm_idx = [findfirst(x -> string(x) == string(df[i, treatment]), arms) for i in 1:n]

    all(isfinite, y) && any(>(0), t) || throw(ArgumentError("finite outcomes and a positive time are required"))
    isfinite(prior_sd) && prior_sd > 0 || throw(ArgumentError("prior_sd must be finite and positive"))
    _, _, cl_rows = _cluster_rows(df[!, cluster])
    K_cl = length(cl_rows)
    r = Vector{Float64}(undef, n)
    plateaux = Vector{Float64}(undef, M)
    rates = similar(plateaux)
    inv_pvar = 1.0 / (Float64(prior_sd)^2)

    # θ = [log_K_1..M, log_k_1..M, log_σb, log_σeps]
    function neglogpost(θ::Vector{Float64})
        logK = view(θ, 1:M)
        logk = view(θ, (M + 1):(2M))
        log_σb = clamp(θ[2M + 1], -8.0, 5.0)
        log_σe = clamp(θ[2M + 2], -8.0, 5.0)
        σb2 = exp(2.0 * log_σb)
        σe2 = exp(2.0 * log_σe)
        @inbounds for a in 1:M
            plateaux[a] = exp(clamp(logK[a], -15.0, 15.0))
            rates[a] = exp(clamp(logk[a], -15.0, 10.0))
        end
        @inbounds for i in 1:n
            a = arm_idx[i]
            r[i] = y[i] - plateaux[a] * (-expm1(-rates[a] * t[i]))
        end
        # Exact Gaussian cluster marginal log-likelihood via Woodbury identity
        ll = 0.0
        @inbounds for g in 1:K_cl
            rows_g = cl_rows[g]
            ng = length(rows_g)
            s_r = 0.0
            s_r2 = 0.0
            for i in rows_g
                ri = r[i]
                s_r += ri
                s_r2 += ri * ri
            end
            denom = σe2 + ng * σb2
            logdet_g = (ng - 1) * log(σe2) + log(denom)
            quad_g = s_r2 / σe2 - (σb2 / (σe2 * denom)) * (s_r * s_r)
            ll += -0.5 * (ng * log(2.0 * pi) + logdet_g + quad_g)
        end
        lp = -0.5 * inv_pvar * sum(abs2, θ)
        return -(ll + lp)
    end

    y_pos = max(mean(abs, y), 0.5)
    t_med = max(median(t[t .> 0.0]), 1.0)
    x0 = vcat(
        fill(log(y_pos), M),
        fill(log(log(2.0) / t_med), M),
        [log(0.3 * y_pos + 0.1), log(0.3 * y_pos + 0.1)],
    )
    opt = _laplace_map_newton(neglogpost, x0; maxiter = Int(maxiter), tol = Float64(tol))
    K_mode = exp.(opt.mode[1:M])
    rate_mode = exp.(opt.mode[(M + 1):(2M)])
    half_time_mode = log(2.0) ./ rate_mode
    status = opt.converged ? :converged : :not_converged
    return BayesianSaturatingReboundFit(
        outcome, treatment, time_col, cluster, arms,
        opt.mode, opt.covariance,
        K_mode, rate_mode, half_time_mode,
        exp(opt.mode[2M + 1]), exp(opt.mode[2M + 2]),
        status,
        (; n_obs = n, n_clusters = K_cl, grad_norm = opt.grad_norm,
           hessian_min = opt.hessian_min, hessian_condition = opt.hessian_condition),
    )
end

"""
    bayesian_rebound_contrasts(fit::BayesianSaturatingReboundFit, times;
        reference, arms = nothing, n_draws = 1000, level = 0.95,
        rng = Random.default_rng())

Evaluate posterior rebound trajectories ``\\mu_a(t) = K_a (1 - e^{-k_a t})`` and
cross-arm contrasts ``\\mu_a(t) - \\mu_{\\text{ref}}(t)`` across `times`, plus
half-rebound time contrasts ``t_{1/2,a} - t_{1/2,\\text{ref}}``.
"""
function bayesian_rebound_contrasts(
    fit::BayesianSaturatingReboundFit,
    times::AbstractVector{<:Real};
    reference,
    arms = nothing,
    n_draws::Integer = 1000,
    level::Real = 0.95,
    rng::AbstractRNG = Random.default_rng(),
)
    fit.status === :converged || throw(ArgumentError("rebound contrasts require a converged fit"))
    n_draws >= 10 && 0 < level < 1 || throw(ArgumentError("require n_draws ≥ 10 and 0 < level < 1"))
    t_grid = Float64.(collect(times))
    !isempty(t_grid) && all(v -> isfinite(v) && v >= 0.0, t_grid) ||
        throw(ArgumentError("times must be non-empty, finite, and >= 0"))
    S = Int(n_draws)
    lvl = Float64(level)
    M = length(fit.arms)
    ref_idx = findfirst(a -> string(a) == string(reference), fit.arms)
    ref_idx === nothing && throw(ArgumentError("reference $reference not found in $(fit.arms)"))
    arm_list = arms === nothing ?
        [a for a in fit.arms if string(a) != string(reference)] :
        collect(arms)

    !isempty(arm_list) && allunique(string.([reference; arm_list])) &&
        all(in(string.(fit.arms)), string.(arm_list)) ||
        throw(ArgumentError("specify distinct non-reference arms from the fitted treatment levels"))
    L_post = cholesky(Symmetric(fit.posterior_covariance)).L
    θ_draws = fit.posterior_mean .+ L_post * randn(rng, length(fit.posterior_mean), S)
    T = length(t_grid)

    traj_draws = Dict{Symbol, Matrix{Float64}}()
    t50_draws = Dict{Symbol, Vector{Float64}}()
    for (idx, a) in enumerate(fit.arms)
        key = Symbol(string(a))
        mat = Matrix{Float64}(undef, T, S)
        t50 = Vector{Float64}(undef, S)
        for s in 1:S
            Ka = exp(clamp(θ_draws[idx, s], -15.0, 15.0))
            ka = exp(clamp(θ_draws[M + idx, s], -15.0, 10.0))
            t50[s] = log(2.0) / ka
            for ti in 1:T
                mat[ti, s] = Ka * (-expm1(-ka * t_grid[ti]))
            end
        end
        traj_draws[key] = mat
        t50_draws[key] = t50
    end

    ref_key = Symbol(string(reference))
    ref_mat = traj_draws[ref_key]
    trajectories = Dict{Symbol, NamedTuple}()
    for a in fit.arms
        k = Symbol(string(a))
        sm = _summarise_mc_draws(traj_draws[k], lvl)
        trajectories[k] = (; mean = sm.mean, sd = sm.sd, lower = sm.lower, upper = sm.upper)
    end
    contrasts = Dict{Symbol, NamedTuple}()
    half_time_contrasts = Dict{Symbol, NamedTuple}()
    α = (1.0 - lvl) / 2.0
    for a in arm_list
        k = Symbol(string(a))
        c_key = Symbol(string(a), "_vs_", string(reference))
        D = traj_draws[k] .- ref_mat
        sm = _summarise_mc_draws(D, lvl)
        contrasts[c_key] = (;
            mean = sm.mean, sd = sm.sd, lower = sm.lower, upper = sm.upper,
            prob_lt = [mean(view(D, ti, :) .< 0.0) for ti in 1:T],
            prob_gt = [mean(view(D, ti, :) .> 0.0) for ti in 1:T],
        )
        dt50 = t50_draws[k] .- t50_draws[ref_key]
        half_time_contrasts[c_key] = (;
            mean = mean(dt50),
            sd = std(dt50),
            lower = quantile(dt50, α),
            upper = quantile(dt50, 1.0 - α),
            prob_gt = mean(dt50 .> 0.0),
        )
    end
    return (;
        times = t_grid,
        reference = reference,
        arms = arm_list,
        trajectories = trajectories,
        contrasts = contrasts,
        half_time_contrasts = half_time_contrasts,
        metadata = (; fit.metadata..., n_draws = S, level = lvl),
    )
end
