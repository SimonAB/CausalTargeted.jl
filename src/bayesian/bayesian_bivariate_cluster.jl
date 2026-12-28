# SPDX-License-Identifier: MIT
# Issue #55: Joint bivariate hierarchical cluster model for coupled
# heterogeneities across two outcomes (Gaussian+Gaussian or Gaussian+Count).

"""
    BayesianBivariateClusterFit

Joint bivariate hierarchical cluster model estimating coupled cross-outcome
cluster random-intercept correlation ``\\rho_{\\text{cluster}}`` (and, for
Gaussian+Gaussian, residual correlation ``\\rho_{\\text{resid}}``) after
adjusting for covariates, via marginal likelihood over cluster random
effects and Laplace posterior over global parameters.
"""
struct BayesianBivariateClusterFit
    outcomes::Tuple{Symbol, Symbol}
    families::Tuple{Symbol, Symbol}
    covariates::Vector{Symbol}
    cluster::Symbol
    param_names::Vector{Symbol}
    posterior_mean::Vector{Float64}
    posterior_covariance::Matrix{Float64}
    beta1_mean::Vector{Float64}
    beta2_mean::Vector{Float64}
    rho_cluster::NamedTuple
    rho_resid::Union{Nothing, NamedTuple}
    sigma_cluster_mode::Tuple{Float64, Float64}
    status::Symbol
    metadata::NamedTuple
end

@inline function _logdet_inv_2x2(a::Float64, b::Float64, d::Float64)
    det = a * d - b * b
    det > 1e-18 || return (NaN, 0.0, 0.0, 0.0)
    inv_det = 1.0 / det
    return (log(det), d * inv_det, -b * inv_det, a * inv_det)
end

"""
    fit_bayesian_bivariate_cluster(data, outcome1, outcome2, covariates = Symbol[];
        cluster, family2 = :gaussian, prior_sd = 3.0,
        n_draws = 1000, level = 0.95, rng = Random.default_rng(),
        quadrature_order = 15, maxiter = 150, tol = 1e-6) -> BayesianBivariateClusterFit

Fit a joint bivariate hierarchical cluster model for `(outcome1, outcome2)`
with correlated cluster random intercepts ``(u_{g1}, u_{g2}) \\sim \\mathcal{N}(0, \\Sigma_g)``.

- `family2 = :gaussian` (default): exact 2×2 Kronecker/Woodbury marginal
  likelihood estimating both ``\\rho_{\\text{cluster}}`` and ``\\rho_{\\text{resid}}``.
- `family2 = :poisson`: Gaussian first outcome + Poisson-log second outcome with
  correlated cluster random intercepts integrated by conditioning on the Gaussian response and applying one-dimensional Gauss–Hermite quadrature.

If the optimiser fails or the curvature check fails, numeric summaries are NaN
and `metadata.intervals_available` is false. Otherwise returns approximate credible intervals and directional probabilities
`prob_lt` (``P(\\rho < 0)``) and `prob_gt` (``P(\\rho > 0)``) in
`fit.rho_cluster` (and `fit.rho_resid` when `family2 === :gaussian`).
"""
function fit_bayesian_bivariate_cluster(
    data::AbstractDataFrame,
    outcome1::Symbol,
    outcome2::Symbol,
    covariates::AbstractVector{Symbol} = Symbol[];
    cluster::Symbol,
    family2::Symbol = :gaussian,
    prior_sd::Real = 3.0,
    n_draws::Integer = 1000,
    level::Real = 0.95,
    rng::AbstractRNG = Random.default_rng(),
    quadrature_order::Int = 15,
    maxiter::Integer = 150,
    tol::Real = 1e-6,
)
    family2 in (:gaussian, :poisson) ||
        throw(ArgumentError("family2 must be :gaussian or :poisson; got :$family2"))
    n_draws >= 10 && 0 < level < 1 || throw(ArgumentError("require n_draws ≥ 10 and 0 < level < 1"))
    isfinite(prior_sd) && prior_sd > 0 || throw(ArgumentError("prior_sd must be finite and positive"))
    covs = collect(Symbol, covariates)
    req = vcat([outcome1, outcome2, cluster], covs)
    for c in req
        hasproperty(data, c) || throw(ArgumentError("data missing column :$c"))
    end
    df = dropmissing(data[:, unique(req)])
    n = nrow(df)
    n >= 8 || throw(ArgumentError("need at least 8 complete rows; got $n"))

    y1 = Float64.(df[!, outcome1])
    y2 = Float64.(df[!, outcome2])
    if family2 === :poisson
        all(v -> isinteger(v) && v >= 0.0, y2) ||
            throw(ArgumentError("outcome2 :$outcome2 must be non-negative integer counts for family2 = :poisson"))
    end

    p = 1 + length(covs)
    X = Matrix{Float64}(undef, n, p)
    X[:, 1] .= 1.0
    for (k, c) in enumerate(covs)
        X[:, k + 1] = Float64.(df[!, c])
    end

    all(isfinite, X) && all(isfinite, y1) && all(isfinite, y2) ||
        throw(ArgumentError("outcomes and predictors must be finite"))
    _, _, cl_rows = _cluster_rows(df[!, cluster])
    K = length(cl_rows)
    K >= 3 || throw(ArgumentError("need at least 3 clusters; got $K"))
    # These buffers belong to this fit and are reused over Hessian evaluations.
    r1 = similar(y1)
    r2 = similar(y2)
    inv_pvar = 1.0 / (Float64(prior_sd)^2)

    lvl = Float64(level)
    α = (1.0 - lvl) / 2.0
    S = Int(n_draws)

    if family2 === :gaussian
        # θ = [β1 (p), β2 (p), log_σb1, log_σb2, atanh_ρb, log_σe1, log_σe2, atanh_ρe]
        function neglogpost_gg(θ::Vector{Float64})
            β1 = view(θ, 1:p)
            β2 = view(θ, (p + 1):(2p))
            sb1 = exp(clamp(θ[2p + 1], -8.0, 5.0))
            sb2 = exp(clamp(θ[2p + 2], -8.0, 5.0))
            ρb = tanh(clamp(θ[2p + 3], -4.0, 4.0))
            se1 = exp(clamp(θ[2p + 4], -8.0, 5.0))
            se2 = exp(clamp(θ[2p + 5], -8.0, 5.0))
            ρe = tanh(clamp(θ[2p + 6], -4.0, 4.0))

            mul!(r1, X, β1)
            @. r1 = y1 - r1
            mul!(r2, X, β2)
            @. r2 = y2 - r2

            # Σ_resid = [se1^2  ρe*se1*se2; ρe*se1*se2  se2^2]
            e11 = se1 * se1; e12 = ρe * se1 * se2; e22 = se2 * se2
            ld_e, ie11, ie12, ie22 = _logdet_inv_2x2(e11, e12, e22)
            isnan(ld_e) && return 1e12

            b11 = sb1 * sb1; b12 = ρb * sb1 * sb2; b22 = sb2 * sb2
            ll = 0.0
            @inbounds for g in 1:K
                rows_g = cl_rows[g]
                ng = length(rows_g)
                m1 = 0.0; m2 = 0.0
                for i in rows_g
                    m1 += r1[i]; m2 += r2[i]
                end
                m1 /= ng; m2 /= ng
                within_q = 0.0
                for i in rows_g
                    d1 = r1[i] - m1
                    d2 = r2[i] - m2
                    within_q += d1 * d1 * ie11 + 2.0 * d1 * d2 * ie12 + d2 * d2 * ie22
                end
                # Σ_mean_g = Σ_resid + ng * Σ_cluster
                ld_m, im11, im12, im22 = _logdet_inv_2x2(
                    e11 + ng * b11, e12 + ng * b12, e22 + ng * b22
                )
                isnan(ld_m) && return 1e12
                between_q = ng * (m1 * m1 * im11 + 2.0 * m1 * m2 * im12 + m2 * m2 * im22)
                ll += -0.5 * (2 * ng * log(2.0 * pi) + (ng - 1) * ld_e + ld_m + within_q + between_q)
            end
            lp = -0.5 * inv_pvar * sum(abs2, θ)
            return -(ll + lp)
        end

        β1_0 = X \ y1
        β2_0 = X \ y2
        s1 = max(std(y1 .- X * β1_0), 0.1)
        s2 = max(std(y2 .- X * β2_0), 0.1)
        x0 = vcat(β1_0, β2_0, [log(0.4 * s1), log(0.4 * s2), 0.0, log(0.7 * s1), log(0.7 * s2), 0.0])
        opt = _laplace_map_newton(neglogpost_gg, x0; maxiter = Int(maxiter), tol = Float64(tol))

        rho_cluster, rho_resid = _correlation_summaries(opt, (2p + 3, 2p + 6), S, α, rng)
        pnames = vcat(
            [Symbol("b1_", i) for i in 1:p],
            [Symbol("b2_", i) for i in 1:p],
            [:log_sigma_b1, :log_sigma_b2, :atanh_rho_cluster, :log_sigma_e1, :log_sigma_e2, :atanh_rho_resid],
        )
        return BayesianBivariateClusterFit(
            (outcome1, outcome2), (:gaussian, :gaussian), covs, cluster,
            pnames, opt.mode, opt.covariance,
            opt.mode[1:p], opt.mode[(p + 1):(2p)],
            rho_cluster, rho_resid,
            (exp(opt.mode[2p + 1]), exp(opt.mode[2p + 2])),
            opt.converged ? :converged : :not_converged,
            (; n_obs = n, n_clusters = K, n_draws = S, level = lvl, grad_norm = opt.grad_norm,
               hessian_min = opt.hessian_min, hessian_condition = opt.hessian_condition,
               quadrature_order = family2 === :poisson ? quadrature_order : nothing,
               intervals_available = opt.converged),
        )
    else
        # Gaussian (y1) + Poisson-log (y2) with correlated cluster random intercepts (b_g1, b_g2).
        # Integrate b_g1 analytically in closed form, then integrate b_g2 | y_g1 with 15-pt GH.
        # θ = [β1 (p), β2 (p), log_σb1, log_σb2, atanh_ρb, log_σe1]
        gh_x, _, log_gh_w = _standard_normal_gh(quadrature_order)
        lqs = similar(gh_x)
        lgamma_y2 = loggamma.(y2 .+ 1.0)

        function neglogpost_gp(θ::Vector{Float64})
            β1 = view(θ, 1:p)
            β2 = view(θ, (p + 1):(2p))
            sb1 = exp(clamp(θ[2p + 1], -8.0, 5.0))
            sb2 = exp(clamp(θ[2p + 2], -8.0, 5.0))
            ρb = tanh(clamp(θ[2p + 3], -4.0, 4.0))
            se1 = exp(clamp(θ[2p + 4], -8.0, 5.0))
            sb1_2 = sb1 * sb1
            sb2_2 = sb2 * sb2
            se1_2 = se1 * se1

            mul!(r1, X, β1)
            @. r1 = y1 - r1
            mul!(r2, X, β2)
            ll = 0.0
            Q = length(gh_x)
            @inbounds for g in 1:K
                rows_g = cl_rows[g]
                ng = length(rows_g)
                s_r1 = 0.0
                s_r1_2 = 0.0
                for i in rows_g
                    ri = r1[i]
                    s_r1 += ri
                    s_r1_2 += ri * ri
                end
                # Exact Gaussian marginal log-likelihood for y1 in cluster g
                denom = se1_2 + ng * sb1_2
                ll1 = -0.5 * (ng * log(2.0 * pi) + (ng - 1) * log(se1_2) + log(denom) +
                    s_r1_2 / se1_2 - (sb1_2 / (se1_2 * denom)) * (s_r1 * s_r1))

                # Exact conditional posterior b_g1 | y_g1 ~ N(μ_b1, v_b1)
                v_b1 = 1.0 / (1.0 / sb1_2 + ng / se1_2)
                μ_b1 = v_b1 * (s_r1 / se1_2)
                # Exact conditional b_g2 | y_g1 ~ N(μ_b2, v_b2)
                slope = ρb * (sb2 / sb1)
                μ_b2 = slope * μ_b1
                v_b2 = sb2_2 * max(1.0 - ρb * ρb, 1e-10) + (slope * slope) * v_b1
                sd_b2 = sqrt(max(v_b2, 1e-12))

                max_lq = -Inf
                for q in 1:Q
                    b2 = μ_b2 + sd_b2 * gh_x[q]
                    ll2 = log_gh_w[q]
                    for i in rows_g
                        e2 = clamp(r2[i] + b2, -20.0, 20.0)
                        ll2 += y2[i] * e2 - exp(e2) - lgamma_y2[i]
                    end
                    lqs[q] = ll2
                    ll2 > max_lq && (max_lq = ll2)
                end
                s = 0.0
                for q in 1:Q
                    s += exp(lqs[q] - max_lq)
                end
                ll += ll1 + max_lq + log(max(s, 1e-300))
            end
            lp = -0.5 * inv_pvar * sum(abs2, θ)
            return -(ll + lp)
        end

        β1_0 = X \ y1
        β2_0 = X \ log.(y2 .+ 0.5)
        s1 = max(std(y1 .- X * β1_0), 0.1)
        x0 = vcat(β1_0, β2_0, [log(0.4 * s1), log(0.4), 0.0, log(0.7 * s1)])
        opt = _laplace_map_newton(neglogpost_gp, x0; maxiter = Int(maxiter), tol = Float64(tol))

        rho_cluster = only(_correlation_summaries(opt, (2p + 3,), S, α, rng))
        pnames = vcat(
            [Symbol("b1_", i) for i in 1:p],
            [Symbol("b2_", i) for i in 1:p],
            [:log_sigma_b1, :log_sigma_b2, :atanh_rho_cluster, :log_sigma_e1],
        )
        return BayesianBivariateClusterFit(
            (outcome1, outcome2), (:gaussian, :poisson), covs, cluster,
            pnames, opt.mode, opt.covariance,
            opt.mode[1:p], opt.mode[(p + 1):(2p)],
            rho_cluster, nothing,
            (exp(opt.mode[2p + 1]), exp(opt.mode[2p + 2])),
            opt.converged ? :converged : :not_converged,
            (; n_obs = n, n_clusters = K, n_draws = S, level = lvl, grad_norm = opt.grad_norm,
               hessian_min = opt.hessian_min, hessian_condition = opt.hessian_condition,
               quadrature_order = family2 === :poisson ? quadrature_order : nothing,
               intervals_available = opt.converged),
        )
    end
end

function _correlation_summaries(opt, indices, S, α, rng)
    if !opt.converged
        return map(indices) do _
            (; mean = NaN, sd = NaN, lower = NaN, upper = NaN, prob_lt = NaN, prob_gt = NaN)
        end
    end
    L = cholesky(Symmetric(opt.covariance)).L
    draws = opt.mode .+ L * randn(rng, length(opt.mode), S)
    return map(indices) do i
        ρ = tanh.(view(draws, i, :))
        lower, upper = quantile(ρ, [α, 1.0 - α])
        (; mean = mean(ρ), sd = std(ρ), lower, upper,
           prob_lt = count(<(0), ρ) / S, prob_gt = count(>(0), ρ) / S)
    end
end
