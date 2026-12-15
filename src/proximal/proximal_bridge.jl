"""Proximal g-computation via linear outcome bridge 2SLS / GMM estimation.

Implements the parametric linear outcome bridge estimator of Miao, Geng &
Tchetgen Tchetgen (2018, *Biometrika*,
[doi:10.1093/biomet/asy038](https://doi.org/10.1093/biomet/asy038)) and
Tchetgen Tchetgen, Ying, Cui, Shi & Miao (2024, *Statistical Science*,
[doi:10.1214/23-STS911](https://doi.org/10.1214/23-STS911)) with exact stacked
M-estimation / GMM sandwich influence functions.
"""

function _extract_proximal_numeric(data::AbstractDataFrame, col::Symbol)::Vector{Float64}
    values = data[!, col]
    any(ismissing, values) && throw(ArgumentError(
        "column :$col contains missing values; apply missing-data handling before proximal estimation",
    ))
    all(x -> x isa Real, values) || throw(ArgumentError(
        "column :$col must contain real numeric or Bool values; got element type $(eltype(values))",
    ))
    out = Float64.(values)
    all(isfinite, out) || throw(ArgumentError(
        "column :$col contains non-finite values (NaN or Inf)",
    ))
    return out
end

function _validate_proximal_result(
    result::CausalDynamics.IdentificationResult,
    outcome::Symbol,
    treatment::Symbol,
    nce::Symbol,
    nco::Symbol,
    covariates::AbstractVector{Symbol},
)
    if !(result.identifiable && result.identification_status === :identified)
        reasons = isempty(result.assumptions) ? "unspecified" : join(string.(result.assumptions), ", ")
        throw(ArgumentError(
            "proximal causal effect is not :identified (identification_status = :$(result.identification_status); " *
            "details: $reasons)",
        ))
    end
    result.strategy === :proximal_bridge || throw(ArgumentError(
        "run_proximal_gformula requires an IdentificationResult with strategy :proximal_bridge; " *
        "got :$(result.strategy)",
    ))

    q = result.query
    q isa CausalDynamics.ProximalQuery || throw(ArgumentError(
        "proximal identification certificate must wrap a ProximalQuery; got $(typeof(q))",
    ))
    for (role, node, col) in (
        (:treatment, q.treatment, treatment),
        (:outcome, q.outcome, outcome),
        (:nce, q.nce, nce),
        (:nco, q.nco, nco),
    )
        if node isa Symbol || node isa AbstractString
            Symbol(node) == col || throw(ArgumentError(
                "identification query $role (:$node) disagrees with column :$col",
            ))
        end
    end

    if all(x -> x isa Symbol || x isa AbstractString, result.adjustment)
        Set(Symbol.(result.adjustment)) == Set(covariates) || throw(ArgumentError(
            "identification adjustment covariates $(Symbol.(result.adjustment)) disagree with " *
            "requested covariates $(collect(covariates))",
        ))
    else
        length(result.adjustment) == length(covariates) || throw(ArgumentError(
            "identification adjustment length $(length(result.adjustment)) disagrees with " *
            "requested covariates length $(length(covariates))",
        ))
    end
    return :identified
end

function _validate_proximal_identification(
    identification,
    outcome::Symbol,
    treatment::Symbol,
    nce::Symbol,
    nco::Symbol,
    covariates::AbstractVector{Symbol},
)
    identification === nothing && return :user_assumed
    if identification isa Symbol
        identification === :identified || throw(ArgumentError(
            "proximal identification must be :identified; got :$identification",
        ))
        return :identified
    elseif identification isa IdentificationCertificate
        identification.trt == treatment && identification.outcome == outcome || throw(ArgumentError(
            "identification certificate treatment/outcome (:$((identification.trt, identification.outcome))) " *
            "must match (:$treatment, :$outcome)",
        ))
        Set(identification.adjustment) == Set(covariates) || throw(ArgumentError(
            "identification certificate adjustment $(identification.adjustment) disagrees with " *
            "requested covariates $(collect(covariates))",
        ))
        return _validate_proximal_result(
            identification.result, outcome, treatment, nce, nco, covariates,
        )
    elseif identification isa CausalDynamics.IdentificationResult
        return _validate_proximal_result(
            identification, outcome, treatment, nce, nco, covariates,
        )
    else
        throw(ArgumentError(
            "identification must be nothing, :identified, IdentificationResult, or IdentificationCertificate; " *
            "got $(typeof(identification))",
        ))
    end
end

"""
    run_proximal_gformula(data, outcome, treatment, nce, nco; covariates=Symbol[], treat_val=1, control_val=0, level=0.95, identification=nothing) -> NamedTuple

Estimate the average treatment effect comparing `treat_val` versus `control_val`
under unmeasured confounding using the linear outcome bridge function
``h(w, a, x) = \\beta_0 + \\beta_a a + \\beta_w w + \\beta_x^\\top x``
(Miao, Geng & Tchetgen Tchetgen 2018, *Biometrika*,
[doi:10.1093/biomet/asy038](https://doi.org/10.1093/biomet/asy038);
Tchetgen Tchetgen et al. 2024, *Statistical Science*,
[doi:10.1214/23-STS911](https://doi.org/10.1214/23-STS911)).

Identifies ``\\beta = (\\beta_0, \\beta_a, \\beta_w, \\beta_x^\\top)^\\top`` from
the conditional moment restriction ``\\mathbb{E}[Y - h(W, A, X) \\mid Z, A, X] = 0``
by two-stage least squares (just-identified linear GMM) with instruments
``Q = [1, A, Z, X]`` and regressors ``R = [1, A, W, X]``, where `nce` is the
negative-control exposure ``Z`` and `nco` is the negative-control outcome ``W``.

Target counterfactual means ``\\hat{\\psi}_a = \\frac{1}{n}\\sum_{i=1}^n \\hat{h}(W_i, a, X_i)``
and contrast ``\\hat{\\tau} = \\hat{\\psi}_1 - \\hat{\\psi}_0`` use the exact
stacked M-estimation / GMM sandwich influence function ``\\phi_{\\tau, i}``
combining bridge-parameter estimation uncertainty and averaging over ``(W, X)``.

If `identification` is supplied (`IdentificationResult`, `IdentificationCertificate`,
or `Symbol`) and is not `:identified`, throws an `ArgumentError`.

Returns a `NamedTuple` with fields:
`estimate`, `ate`, `psi_1`, `psi_0`, `se`, `ci_lower`, `ci_upper`, `ic`,
`bridge_coef`, `first_stage_f`, `method` (`:proximal_2sls`), `n`, `bridge_names`,
and `identification_status`.
"""
function run_proximal_gformula(
    data::AbstractDataFrame,
    outcome::Symbol,
    treatment::Symbol,
    nce::Symbol,
    nco::Symbol;
    covariates::AbstractVector{Symbol} = Symbol[],
    treat_val::Real = 1,
    control_val::Real = 0,
    level::Float64 = 0.95,
    identification = nothing,
)
    0.0 < level < 1.0 || throw(ArgumentError(
        "level must lie strictly between 0 and 1; got $level",
    ))
    a1 = Float64(treat_val)
    a0 = Float64(control_val)
    (isfinite(a1) && isfinite(a0)) || throw(ArgumentError(
        "treat_val and control_val must be finite real numbers",
    ))

    cov_list = collect(Symbol, covariates)
    length(unique(cov_list)) == length(cov_list) || throw(ArgumentError(
        "covariates must be unique; received $(repr(cov_list))",
    ))
    core_cols = Symbol[outcome, treatment, nce, nco]
    length(unique(core_cols)) == 4 || throw(ArgumentError(
        "outcome, treatment, nce, and nco must be distinct columns; got $(repr(core_cols))",
    ))
    isempty(intersect(Set(core_cols), Set(cov_list))) || throw(ArgumentError(
        "covariates must not overlap with outcome, treatment, nce, or nco",
    ))

    id_status = _validate_proximal_identification(
        identification, outcome, treatment, nce, nco, cov_list,
    )

    _validate_requested_columns(data, core_cols)
    y = _extract_proximal_numeric(data, outcome)
    a = _extract_proximal_numeric(data, treatment)
    z = _extract_proximal_numeric(data, nce)
    w = _extract_proximal_numeric(data, nco)

    n = length(y)
    schema = fit_covariate_schema(data, cov_list)
    X_cov = transform_covariates(schema, data)
    k = size(X_cov, 2)
    p = 3 + k
    n > p || throw(ArgumentError(
        "insufficient observations ($n) for $p proximal bridge regressors",
    ))

    ones_col = ones(Float64, n)
    R = hcat(ones_col, a, w, X_cov)
    Q = hcat(ones_col, a, z, X_cov)
    C = hcat(ones_col, a, X_cov)

    F_C = qr(C)
    diag_C = abs.(diag(F_C.R))
    max_C = isempty(diag_C) ? 1.0 : maximum(diag_C)
    minimum(diag_C) > 1e-10 * max(1.0, max_C) || throw(ArgumentError(
        "exogenous design [1, A, X] is singular or rank-deficient",
    ))

    F_Q = qr(Q)
    diag_Q = abs.(diag(F_Q.R))
    max_Q = isempty(diag_Q) ? 1.0 : maximum(diag_Q)
    minimum(diag_Q) > 1e-10 * max(1.0, max_Q) || throw(ArgumentError(
        "proximal instrument matrix [1, A, Z, X] is singular or rank-deficient " *
        "(check that nce :$nce varies independently of treatment and covariates)",
    ))

    # First-stage partial F-statistic for excluded instrument Z in W ~ [1, A, X, Z]
    C_orth = Matrix(F_C.Q)
    Q_orth = Matrix(F_Q.Q)
    w_res_restricted = w .- C_orth * (transpose(C_orth) * w)
    w_res_full = w .- Q_orth * (transpose(Q_orth) * w)
    ssr_restricted = sum(abs2, w_res_restricted)
    ssr_full = sum(abs2, w_res_full)
    first_stage_f = if ssr_full <= 1e-30 * max(1.0, ssr_restricted)
        ssr_restricted > 1e-30 ? Inf : 0.0
    else
        max(ssr_restricted - ssr_full, 0.0) / (ssr_full / (n - p))
    end

    # Just-identified 2SLS / GMM moment matrix M = (1/n) Q' R
    M = (transpose(Q) * R) ./ n
    svals = svdvals(M)
    minimum(svals) > 1e-10 * max(1.0, maximum(svals)) || throw(ArgumentError(
        "proximal 2SLS moment matrix Q'R is singular; nco :$nco has insufficient " *
        "conditional relevance with nce :$nce given treatment and covariates " *
        "(first_stage_f = $(round(first_stage_f; digits = 4)))",
    ))

    M_lu = lu(M)
    bridge_coef = M_lu \ ((transpose(Q) * y) ./ n)
    resid = y .- R * bridge_coef

    # Stacked M-estimation / GMM influence functions:
    #   φ_β,i = M^{-1} Q_i e_i
    #   φ_ψa,i = (ĥ(W_i, a, X_i) - ψ̂_a) + R̄(a)' φ_β,i
    #   φ_τ,i = φ_ψ1,i - φ_ψ0,i
    Qe = Q .* resid
    phi_beta = Qe / transpose(M_lu)

    R1 = copy(R)
    R1[:, 2] .= a1
    R0 = copy(R)
    R0[:, 2] .= a0

    h1 = R1 * bridge_coef
    h0 = R0 * bridge_coef
    psi_1 = mean(h1)
    psi_0 = mean(h0)
    ate = psi_1 - psi_0

    rbar1 = vec(mean(R1; dims = 1))
    rbar0 = vec(mean(R0; dims = 1))
    phi_psi1 = (h1 .- psi_1) .+ phi_beta * rbar1
    phi_psi0 = (h0 .- psi_0) .+ phi_beta * rbar0
    ic = phi_psi1 .- phi_psi0
    ic .-= mean(ic)

    se = sqrt(sum(abs2, ic) / n^2)
    ci_lower, ci_upper = wald_ci(ate, se; alpha = 1.0 - level)

    bridge_names = vcat(
        String["(Intercept)", string(treatment), string(nco)],
        schema.feature_names,
    )

    return (
        estimate = ate,
        ate = ate,
        psi_1 = psi_1,
        psi_0 = psi_0,
        se = se,
        ci_lower = ci_lower,
        ci_upper = ci_upper,
        ic = ic,
        bridge_coef = bridge_coef,
        first_stage_f = first_stage_f,
        method = :proximal_2sls,
        n = n,
        bridge_names = bridge_names,
        identification_status = id_status,
    )
end
