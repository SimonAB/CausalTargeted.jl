"""Instrumental-variable (2SLS / Wald with HC1) and frontdoor (Pearl / Fulcher EIF) estimators."""

function _extract_finite_numeric(
    df::AbstractDataFrame,
    col::Symbol;
    role::AbstractString = "variable",
)::Vector{Float64}
    hasproperty(df, col) || throw(ArgumentError(
        "$role column :$col not found in DataFrame",
    ))
    raw = df[!, col]
    any(ismissing, raw) && throw(ArgumentError(
        "$role column :$col contains missing values; apply missing-data handling first",
    ))
    out = try
        Float64.(raw)
    catch
        throw(ArgumentError(
            "$role column :$col must be numeric; got element type $(eltype(raw))",
        ))
    end
    all(isfinite, out) || throw(ArgumentError(
        "$role column :$col contains non-finite values (NaN or Inf)",
    ))
    return out
end

function _is_binary_01(x::Vector{Float64})::Bool
    has_zero = false
    has_one = false
    @inbounds for v in x
        if v == 0.0
            has_zero = true
        elseif v == 1.0
            has_one = true
        else
            return false
        end
    end
    return has_zero && has_one
end

function _check_distinct_columns(pairs::Pair{Symbol, <:AbstractString}...)
    seen = Dict{Symbol, String}()
    for (col, role) in pairs
        if haskey(seen, col)
            throw(ArgumentError(
                "column :$col cannot serve as both $(seen[col]) and $role",
            ))
        end
        seen[col] = String(role)
    end
    return nothing
end

function _check_identification_gate(
    identification,
    expected_strategy::Symbol,
    outcome::Symbol,
    treatment::Symbol;
    covariates::Vector{Symbol} = Symbol[],
    instrument::Union{Nothing, Symbol} = nothing,
    mediator::Union{Nothing, Symbol} = nothing,
)
    identification === nothing && return nothing

    res = if identification isa IdentificationCertificate
        identification.result
    elseif identification isa CausalDynamics.IdentificationResult
        identification
    else
        throw(ArgumentError(
            "identification must be nothing, IdentificationResult, or IdentificationCertificate; " *
            "got $(typeof(identification))",
        ))
    end

    if !(res.identifiable && res.identification_status === :identified)
        throw(ArgumentError(
            "identification certificate does not establish identification " *
            "(identifiable=$(res.identifiable), status=:$(res.identification_status))",
        ))
    end

    if res.strategy !== expected_strategy
        throw(ArgumentError(
            "identification strategy :$(res.strategy) does not match required strategy :$expected_strategy",
        ))
    end

    if identification isa IdentificationCertificate
        identification.trt == treatment || throw(ArgumentError(
            "certificate treatment :$(identification.trt) does not match :$treatment",
        ))
        identification.outcome == outcome || throw(ArgumentError(
            "certificate outcome :$(identification.outcome) does not match :$outcome",
        ))
        if expected_strategy === :frontdoor && mediator !== nothing && !isempty(identification.mediators)
            mediator in identification.mediators || throw(ArgumentError(
                "mediator :$mediator is not in certified mediators $(identification.mediators)",
            ))
        end
    end

    q = res.query
    if expected_strategy === :instrumental_variable && q isa CausalDynamics.InstrumentalVariableQuery
        if q.treatment isa Symbol && q.treatment != treatment
            throw(ArgumentError(
                "query treatment :$(q.treatment) does not match :$treatment",
            ))
        end
        if q.outcome isa Symbol && q.outcome != outcome
            throw(ArgumentError(
                "query outcome :$(q.outcome) does not match :$outcome",
            ))
        end
        if instrument !== nothing && q.instrument isa Symbol && q.instrument != instrument
            throw(ArgumentError(
                "query instrument :$(q.instrument) does not match :$instrument",
            ))
        end
        if !isempty(res.adjustment) && all(x -> x isa Symbol, res.adjustment)
            req = Set(Symbol.(res.adjustment))
            issubset(req, Set(covariates)) || throw(ArgumentError(
                "covariates $(covariates) omit required IV conditioning variable(s) $(collect(req))",
            ))
        end
    elseif expected_strategy === :frontdoor && q isa CausalDynamics.FrontdoorQuery
        if q.treatment isa Symbol && q.treatment != treatment
            throw(ArgumentError(
                "query treatment :$(q.treatment) does not match :$treatment",
            ))
        end
        if q.outcome isa Symbol && q.outcome != outcome
            throw(ArgumentError(
                "query outcome :$(q.outcome) does not match :$outcome",
            ))
        end
        if mediator !== nothing && !isempty(res.mediators) && all(x -> x isa Symbol, res.mediators)
            mediator in Symbol.(res.mediators) || throw(ArgumentError(
                "mediator :$mediator is not in certified frontdoor mediators $(res.mediators)",
            ))
        end
    end

    return nothing
end

function _fit_linear_coef(X::Matrix{Float64}, y::Vector{Float64}; ridge::Float64 = 1e-8)
    return _fit_weighted_gaussian_glm(X, y, ones(Float64, length(y)); ridge = ridge)
end

function _fit_logistic_coef(X::Matrix{Float64}, y::Vector{Float64}; ridge::Float64 = 1e-6)
    n = length(y)
    coef = try
        m = GLM.glm(X, y, Binomial(), LogitLink())
        c = Float64.(GLM.coef(m))
        all(isfinite, c) ? c : _fit_weighted_binomial_glm(X, y, ones(Float64, n); ridge = ridge)
    catch
        _fit_weighted_binomial_glm(X, y, ones(Float64, n); ridge = ridge)
    end
    return coef
end

function _gauss_hermite_normal(k::Int = 15)
    J = SymTridiagonal(zeros(Float64, k), sqrt.(collect(1.0:(k - 1))))
    F = eigen(J)
    return F.values, vec(F.vectors[1, :] .^ 2)
end

"""
    run_iv_estimator(data, outcome, treatment, instrument; covariates=Symbol[], level=0.95, identification=nothing) -> NamedTuple

Two-stage least squares (2SLS / Wald) instrumental-variable estimator with
heteroskedasticity-robust (HC1) sandwich variance, Wald confidence interval, and
robust first-stage partial F-statistic (`first_stage_f`,
`weak_instrument_warning = first_stage_f < 10.0`).

When `identification` (`IdentificationResult` or `IdentificationCertificate`) is
provided, verifies that `identifiable == true`, `identification_status === :identified`,
and `strategy === :instrumental_variable`, refusing otherwise with `ArgumentError`.

# References
- Angrist, J. D., & Pischke, J. S. (2009). *Mostly Harmless Econometrics*, Chapter 4.
- Staiger, D., & Stock, J. H. (1997). Instrumental variables regression with weak instruments. *Econometrica*, 65(3), 557–586.
"""
function run_iv_estimator(
    data::AbstractDataFrame,
    outcome::Symbol,
    treatment::Symbol,
    instrument::Symbol;
    covariates::AbstractVector{Symbol} = Symbol[],
    level::Float64 = 0.95,
    identification = nothing,
)
    0.0 < level < 1.0 || throw(ArgumentError(
        "level must lie strictly between 0 and 1, got $level",
    ))
    cov_list = collect(Symbol, covariates)
    _check_distinct_columns(
        outcome => "outcome",
        treatment => "treatment",
        instrument => "instrument",
    )
    for c in cov_list
        c in (outcome, treatment, instrument) && throw(ArgumentError(
            "covariate :$c cannot duplicate outcome, treatment, or instrument",
        ))
    end

    _check_identification_gate(
        identification,
        :instrumental_variable,
        outcome,
        treatment;
        covariates = cov_list,
        instrument = instrument,
    )

    y = _extract_finite_numeric(data, outcome; role = "outcome")
    a = _extract_finite_numeric(data, treatment; role = "treatment")
    z = _extract_finite_numeric(data, instrument; role = "instrument")
    W = covariate_design_matrix(data, cov_list)

    n = length(y)
    p = 1 + size(W, 2)
    n > p || throw(ArgumentError(
        "2SLS requires n > p (got n=$n, p=$p)",
    ))
    std(z) > 0.0 || throw(ArgumentError(
        "instrument :$instrument has zero variance",
    ))
    std(a) > 0.0 || throw(ArgumentError(
        "treatment :$treatment has zero variance",
    ))

    X = hcat(a, W)
    Zmat = hcat(z, W)

    # First stage: A ~ Z + W with HC1 robust partial F-statistic for Z
    ZtZ = transpose(Zmat) * Zmat
    F_zz = cholesky(Symmetric(ZtZ); check = false)
    issuccess(F_zz) || throw(ArgumentError(
        "instrument and covariate design matrix is singular or collinear",
    ))
    pi_hat = F_zz \ (transpose(Zmat) * a)
    v_hat = a .- Zmat * pi_hat
    ZtZ_inv = inv(F_zz)
    meat_fs = transpose(Zmat) * ((v_hat .^ 2) .* Zmat)
    hc1_factor = n / (n - p)
    V_fs_hc1 = hc1_factor .* (ZtZ_inv * meat_fs * ZtZ_inv)
    se_pi1 = sqrt(max(V_fs_hc1[1, 1], 0.0))
    first_stage_f = se_pi1 > 0.0 ? (pi_hat[1] / se_pi1)^2 : 0.0
    weak_warning = first_stage_f < 10.0
    if weak_warning
        @warn "Weak instrument detected for :$instrument -> :$treatment (first_stage_f=$(round(first_stage_f; digits=2)) < 10.0)"
    end

    # Second stage: exact 2SLS with structural residuals evaluated at actual X
    ZtX = transpose(Zmat) * X
    F_zx = lu(ZtX; check = false)
    if !issuccess(F_zx) || abs(pi_hat[1]) <= 1e-12
        throw(ArgumentError(
            "2SLS system is singular: instrument :$instrument has negligible partial relevance for :$treatment",
        ))
    end
    theta = F_zx \ (transpose(Zmat) * y)
    estimate = Float64(theta[1])
    u_hat = y .- X * theta

    # HC1 sandwich variance and centred influence curve for theta[1]
    e1 = zeros(Float64, p)
    e1[1] = 1.0
    w_ic = transpose(ZtX) \ e1
    ic_raw = (Zmat * w_ic) .* u_hat .* (n * sqrt(hc1_factor))
    ic = ic_raw .- mean(ic_raw)
    se = sqrt(sum(abs2, ic_raw) / n^2)
    ci_lower, ci_upper = wald_ci(estimate, se; alpha = 1.0 - level)

    return (
        estimate = estimate,
        se = se,
        ci_lower = ci_lower,
        ci_upper = ci_upper,
        first_stage_f = first_stage_f,
        weak_instrument_warning = weak_warning,
        ic = ic,
        n = n,
        method = :iv_2sls,
    )
end

function _eval_outcome_model(
    beta::Vector{Float64},
    W_cov::Matrix{Float64},
    m_val::AbstractVector{Float64},
    a_val::AbstractVector{Float64},
    y_is_binary::Bool,
)::Vector{Float64}
    n, k = size(W_cov)
    eta = fill(beta[1], n) .+ beta[2] .* m_val .+ beta[3] .* a_val
    if k > 1
        mul!(eta, view(W_cov, :, 2:k), view(beta, 4:length(beta)), 1.0, 1.0)
    end
    return y_is_binary ? _expit_stable.(eta) : eta
end

"""
    run_frontdoor_estimator(data, outcome, treatment, mediator; covariates=Symbol[], level=0.95, identification=nothing) -> NamedTuple

Pearl (1995) / Fulcher et al. (2020) frontdoor plug-in and one-step efficient
influence function (EIF) estimator for binary or continuous `treatment` and
`mediator`, using linear/logistic parametric nuisance models.

- When `treatment` is binary `{0, 1}`, estimates the average treatment effect
  ``\\mathbb{E}[Y(1) - Y(0)]`` via the Fulcher et al. (2020, Theorem 1) one-step EIF.
- When `treatment` is continuous, estimates the average causal derivative
  ``\\mathbb{E}[\\partial_a \\mathbb{E}[Y(a) \\mid W]]`` via the corresponding
  frontdoor derivative EIF.

When `identification` (`IdentificationResult` or `IdentificationCertificate`) is
provided, verifies that `identifiable == true`, `identification_status === :identified`,
and `strategy === :frontdoor`, refusing otherwise with `ArgumentError`.

# References
- Pearl, J. (1995). Causal diagrams for empirical research. *Biometrika*, 82(4), 669–688.
- Fulcher, I. R., Shpitser, I., Marealle, S., & Tchetgen Tchetgen, E. J. (2020).
  Robust inference on population indirect causal effects: the generalized front door criterion.
  *JRSS-B*, 82(1), 199–214.
"""
function run_frontdoor_estimator(
    data::AbstractDataFrame,
    outcome::Symbol,
    treatment::Symbol,
    mediator::Symbol;
    covariates::AbstractVector{Symbol} = Symbol[],
    level::Float64 = 0.95,
    identification = nothing,
)
    0.0 < level < 1.0 || throw(ArgumentError(
        "level must lie strictly between 0 and 1, got $level",
    ))
    cov_list = collect(Symbol, covariates)
    _check_distinct_columns(
        outcome => "outcome",
        treatment => "treatment",
        mediator => "mediator",
    )
    for c in cov_list
        c in (outcome, treatment, mediator) && throw(ArgumentError(
            "covariate :$c cannot duplicate outcome, treatment, or mediator",
        ))
    end

    _check_identification_gate(
        identification,
        :frontdoor,
        outcome,
        treatment;
        covariates = cov_list,
        mediator = mediator,
    )

    y = _extract_finite_numeric(data, outcome; role = "outcome")
    a = _extract_finite_numeric(data, treatment; role = "treatment")
    m = _extract_finite_numeric(data, mediator; role = "mediator")
    W_cov = covariate_design_matrix(data, cov_list)

    n = length(y)
    k = size(W_cov, 2)
    n > k + 2 || throw(ArgumentError(
        "frontdoor estimator requires n > k + 2 (got n=$n, k=$k)",
    ))
    std(a) > 0.0 || throw(ArgumentError("treatment :$treatment has zero variance"))
    std(m) > 0.0 || throw(ArgumentError("mediator :$mediator has zero variance"))

    a_is_binary = _is_binary_01(a)
    m_is_binary = _is_binary_01(m)
    y_is_binary = _is_binary_01(y)

    X_AW = outcome_design_matrix(W_cov, a)
    X_MAW = Matrix{Float64}(undef, n, k + 2)
    @inbounds begin
        X_MAW[:, 1] .= W_cov[:, 1]
        X_MAW[:, 2] .= m
        X_MAW[:, 3] .= a
        if k > 1
            X_MAW[:, 4:end] .= W_cov[:, 2:end]
        end
    end

    # Outcome nuisance μ(M, A, W) = E[Y | M, A, W]
    beta_Y = y_is_binary ? _fit_logistic_coef(X_MAW, y) : _fit_linear_coef(X_MAW, y)
    mu_obs = _eval_outcome_model(beta_Y, W_cov, m, a, y_is_binary)

    # Mediator nuisance P(M | A, W)
    if m_is_binary
        alpha_M = _fit_logistic_coef(X_AW, m)
        pM_fn = a_val -> clamp.(
            _expit_stable.(outcome_design_matrix(W_cov, a_val) * alpha_M),
            1e-3,
            1.0 - 1e-3,
        )
    else
        alpha_M = _fit_linear_coef(X_AW, m)
        mM_fn = a_val -> outcome_design_matrix(W_cov, a_val) * alpha_M
        m_M_obs = X_AW * alpha_M
        df_M = max(n - size(X_AW, 2), 1)
        sigma_M = max(sqrt(sum(abs2, m .- m_M_obs) / df_M), 1e-6)
    end

    gh_z, gh_w = _gauss_hermite_normal(15)
    max_ratio = 50.0

    if a_is_binary
        gamma_A = _fit_logistic_coef(W_cov, a)
        pi1 = clamp.(_expit_stable.(W_cov * gamma_A), 1e-3, 1.0 - 1e-3)
        pi0 = 1.0 .- pi1

        ones_n = ones(Float64, n)
        zeros_n = zeros(Float64, n)
        mu_m_1 = _eval_outcome_model(beta_Y, W_cov, m, ones_n, y_is_binary)
        mu_m_0 = _eval_outcome_model(beta_Y, W_cov, m, zeros_n, y_is_binary)
        mu_bar_obs = pi1 .* mu_m_1 .+ pi0 .* mu_m_0

        if m_is_binary
            pM_1 = pM_fn(ones_n)
            pM_0 = pM_fn(zeros_n)
            pM_obs = pM_fn(a)
            pM_obs_i = ifelse.(m .== 1.0, pM_obs, 1.0 .- pM_obs)
            pM_1_i = ifelse.(m .== 1.0, pM_1, 1.0 .- pM_1)
            pM_0_i = ifelse.(m .== 1.0, pM_0, 1.0 .- pM_0)
            ratio1 = clamp.(pM_1_i ./ pM_obs_i, 0.0, max_ratio)
            ratio0 = clamp.(pM_0_i ./ pM_obs_i, 0.0, max_ratio)

            mu_bar_1 = pi1 .* _eval_outcome_model(beta_Y, W_cov, ones_n, ones_n, y_is_binary) .+
                       pi0 .* _eval_outcome_model(beta_Y, W_cov, ones_n, zeros_n, y_is_binary)
            mu_bar_0 = pi1 .* _eval_outcome_model(beta_Y, W_cov, zeros_n, ones_n, y_is_binary) .+
                       pi0 .* _eval_outcome_model(beta_Y, W_cov, zeros_n, zeros_n, y_is_binary)
            gamma1 = pM_1 .* mu_bar_1 .+ (1.0 .- pM_1) .* mu_bar_0
            gamma0 = pM_0 .* mu_bar_1 .+ (1.0 .- pM_0) .* mu_bar_0

            mu_1_a = _eval_outcome_model(beta_Y, W_cov, ones_n, a, y_is_binary)
            mu_0_a = _eval_outcome_model(beta_Y, W_cov, zeros_n, a, y_is_binary)
            nu1 = pM_1 .* mu_1_a .+ (1.0 .- pM_1) .* mu_0_a
            nu0 = pM_0 .* mu_1_a .+ (1.0 .- pM_0) .* mu_0_a
        else
            mM_1 = mM_fn(ones_n)
            mM_0 = mM_fn(zeros_n)
            inv_2s2 = 0.5 / (sigma_M * sigma_M)
            d_obs2 = (m .- m_M_obs) .^ 2
            ratio1 = clamp.(exp.(clamp.(-((m .- mM_1) .^ 2 .- d_obs2) .* inv_2s2, -40.0, 40.0)), 0.0, max_ratio)
            ratio0 = clamp.(exp.(clamp.(-((m .- mM_0) .^ 2 .- d_obs2) .* inv_2s2, -40.0, 40.0)), 0.0, max_ratio)

            if !y_is_binary
                gamma1 = pi1 .* _eval_outcome_model(beta_Y, W_cov, mM_1, ones_n, false) .+
                         pi0 .* _eval_outcome_model(beta_Y, W_cov, mM_1, zeros_n, false)
                gamma0 = pi1 .* _eval_outcome_model(beta_Y, W_cov, mM_0, ones_n, false) .+
                         pi0 .* _eval_outcome_model(beta_Y, W_cov, mM_0, zeros_n, false)
                nu1 = _eval_outcome_model(beta_Y, W_cov, mM_1, a, false)
                nu0 = _eval_outcome_model(beta_Y, W_cov, mM_0, a, false)
            else
                gamma1 = zeros(Float64, n)
                gamma0 = zeros(Float64, n)
                nu1 = zeros(Float64, n)
                nu0 = zeros(Float64, n)
                for (zk, wk) in zip(gh_z, gh_w)
                    mk1 = mM_1 .+ sigma_M * zk
                    mk0 = mM_0 .+ sigma_M * zk
                    gamma1 .+= wk .* (
                        pi1 .* _eval_outcome_model(beta_Y, W_cov, mk1, ones_n, true) .+
                        pi0 .* _eval_outcome_model(beta_Y, W_cov, mk1, zeros_n, true)
                    )
                    gamma0 .+= wk .* (
                        pi1 .* _eval_outcome_model(beta_Y, W_cov, mk0, ones_n, true) .+
                        pi0 .* _eval_outcome_model(beta_Y, W_cov, mk0, zeros_n, true)
                    )
                    nu1 .+= wk .* _eval_outcome_model(beta_Y, W_cov, mk1, a, true)
                    nu0 .+= wk .* _eval_outcome_model(beta_Y, W_cov, mk0, a, true)
                end
            end
        end

        phi1 = ratio1 .* (y .- mu_obs) .+ (a ./ pi1) .* (mu_bar_obs .- gamma1) .+ nu1
        phi0 = ratio0 .* (y .- mu_obs) .+ ((1.0 .- a) ./ pi0) .* (mu_bar_obs .- gamma0) .+ nu0
        phi = phi1 .- phi0
        plugin_estimate = mean(gamma1 .- gamma0)
    else
        # Continuous treatment: average causal derivative E[∂_a E[Y(a) | W]]
        gamma_A = _fit_linear_coef(W_cov, a)
        m_A = W_cov * gamma_A
        df_A = max(n - k, 1)
        sigma_A = max(sqrt(sum(abs2, a .- m_A) / df_A), 1e-6)
        s_A = (a .- m_A) ./ (sigma_A * sigma_A)

        if !y_is_binary
            mu_bar_obs = _eval_outcome_model(beta_Y, W_cov, m, m_A, false)
        else
            mu_bar_obs = zeros(Float64, n)
            for (zk, wk) in zip(gh_z, gh_w)
                ak = m_A .+ sigma_A * zk
                mu_bar_obs .+= wk .* _eval_outcome_model(beta_Y, W_cov, m, ak, true)
            end
        end

        if m_is_binary
            alpha_A = alpha_M[2]
            pM_obs = pM_fn(a)
            pM_obs_i = ifelse.(m .== 1.0, pM_obs, 1.0 .- pM_obs)
            dp1_obs = alpha_A .* pM_obs .* (1.0 .- pM_obs)

            ones_n = ones(Float64, n)
            zeros_n = zeros(Float64, n)
            if !y_is_binary
                mu_bar_1 = _eval_outcome_model(beta_Y, W_cov, ones_n, m_A, false)
                mu_bar_0 = _eval_outcome_model(beta_Y, W_cov, zeros_n, m_A, false)
            else
                mu_bar_1 = zeros(Float64, n)
                mu_bar_0 = zeros(Float64, n)
                for (zk, wk) in zip(gh_z, gh_w)
                    ak = m_A .+ sigma_A * zk
                    mu_bar_1 .+= wk .* _eval_outcome_model(beta_Y, W_cov, ones_n, ak, true)
                    mu_bar_0 .+= wk .* _eval_outcome_model(beta_Y, W_cov, zeros_n, ak, true)
                end
            end

            gamma_obs = pM_obs .* mu_bar_1 .+ (1.0 .- pM_obs) .* mu_bar_0
            dgamma_obs = dp1_obs .* (mu_bar_1 .- mu_bar_0)

            E_dp1 = zeros(Float64, n)
            for (zk, wk) in zip(gh_z, gh_w)
                ak = m_A .+ sigma_A * zk
                pk = pM_fn(ak)
                E_dp1 .+= wk .* (alpha_A .* pk .* (1.0 .- pk))
            end
            E_dgamma = E_dp1 .* (mu_bar_1 .- mu_bar_0)
            nu_deriv_obs = E_dp1 .* (
                _eval_outcome_model(beta_Y, W_cov, ones_n, a, y_is_binary) .-
                _eval_outcome_model(beta_Y, W_cov, zeros_n, a, y_is_binary)
            )
            dpM_i = ifelse.(m .== 1.0, E_dp1, -E_dp1)
            ratio_deriv = clamp.(dpM_i ./ pM_obs_i, -max_ratio, max_ratio)
            phi = dgamma_obs .+ nu_deriv_obs .- E_dgamma .+
                  s_A .* (mu_bar_obs .- gamma_obs) .+
                  ratio_deriv .* (y .- mu_obs)
            plugin_estimate = mean(dgamma_obs)
        else
            alpha_A = alpha_M[2]
            mu_M_W = mM_fn(m_A)
            var_M_W = alpha_A * alpha_A * sigma_A * sigma_A + sigma_M * sigma_M
            sd_M_W = sqrt(var_M_W)

            log_ratio_M = -((m .- mu_M_W) .^ 2) ./ (2.0 * var_M_W) .+
                          ((m .- m_M_obs) .^ 2) ./ (2.0 * sigma_M * sigma_M)
            ratio_M = (sigma_M / sd_M_W) .* exp.(clamp.(log_ratio_M, -40.0, 40.0))
            ratio_deriv = clamp.(
                alpha_A .* ratio_M .* ((m .- mu_M_W) ./ var_M_W),
                -max_ratio,
                max_ratio,
            )

            if !y_is_binary
                beta_M = beta_Y[2]
                gamma_obs = _eval_outcome_model(beta_Y, W_cov, m_M_obs, m_A, false)
                slope = alpha_A * beta_M
                dgamma_obs = fill(slope, n)
                E_dgamma = fill(slope, n)
                nu_deriv_obs = fill(slope, n)
            else
                gamma_obs = zeros(Float64, n)
                dgamma_obs = zeros(Float64, n)
                E_dgamma = zeros(Float64, n)
                nu_deriv_obs = zeros(Float64, n)
                for (zk, wk) in zip(gh_z, gh_w)
                    mk_obs = m_M_obs .+ sigma_M * zk
                    mk_marg = mu_M_W .+ sd_M_W * zk
                    mu_bar_mk_obs = zeros(Float64, n)
                    mu_bar_mk_marg = zeros(Float64, n)
                    for (za, wa) in zip(gh_z, gh_w)
                        ak = m_A .+ sigma_A * za
                        mu_bar_mk_obs .+= wa .* _eval_outcome_model(beta_Y, W_cov, mk_obs, ak, true)
                        mu_bar_mk_marg .+= wa .* _eval_outcome_model(beta_Y, W_cov, mk_marg, ak, true)
                    end
                    gamma_obs .+= wk .* mu_bar_mk_obs
                    dgamma_obs .+= wk .* (alpha_A * zk / sigma_M) .* mu_bar_mk_obs
                    E_dgamma .+= wk .* (alpha_A * zk / sd_M_W) .* mu_bar_mk_marg
                    nu_deriv_obs .+= wk .* (alpha_A * zk / sd_M_W) .*
                                     _eval_outcome_model(beta_Y, W_cov, mk_marg, a, true)
                end
            end

            phi = dgamma_obs .+ nu_deriv_obs .- E_dgamma .+
                  s_A .* (mu_bar_obs .- gamma_obs) .+
                  ratio_deriv .* (y .- mu_obs)
            plugin_estimate = mean(dgamma_obs)
        end
    end

    estimate = mean(phi)
    ic = phi .- estimate
    se = sqrt(sum(abs2, ic) / (n * (n - 1)))
    ci_lower, ci_upper = wald_ci(estimate, se; alpha = 1.0 - level)

    return (
        estimate = estimate,
        plugin_estimate = plugin_estimate,
        se = se,
        ci_lower = ci_lower,
        ci_upper = ci_upper,
        ic = ic,
        n = n,
        treatment_type = a_is_binary ? :binary : :continuous,
        mediator_type = m_is_binary ? :binary : :continuous,
        method = :frontdoor,
    )
end

export run_iv_estimator, run_frontdoor_estimator
