"""Difference-in-differences estimators: canonical 2×2, doubly robust 2×2, and staggered adoption.

# References

- Abadie (2005) — semiparametric DiD
- Sant'Anna & Zhao (2020, *Journal of Econometrics*, doi:10.1016/j.jeconom.2020.06.003) — doubly robust DiD (DR-DiD)
- Callaway & Sant'Anna (2021, *Journal of Econometrics*, doi:10.1016/j.jeconom.2020.12.001) — staggered DiD with group-time ATTs
"""

function _did_safe_solve_sym(
    A::AbstractMatrix{Float64},
    b::AbstractVector{Float64};
    ridge::Float64 = 1e-8,
)
    F = cholesky(Symmetric(Matrix(A)); check = false)
    if issuccess(F)
        x = F \ b
        all(isfinite, x) && return x
    end
    p = size(A, 1)
    A_reg = Matrix(A) + ridge * I(p)
    F_reg = cholesky(Symmetric(A_reg); check = false)
    if issuccess(F_reg)
        x = F_reg \ b
        all(isfinite, x) && return x
    end
    return pinv(A_reg) * b
end

function _did_fit_logistic(
    X::Matrix{Float64},
    G::Vector{Float64};
    clip::Float64 = 1e-3,
)
    n = length(G)
    p_raw = try
        m = GLM.glm(X, G, Binomial(), LogitLink())
        clamp.(Float64.(vec(GLM.predict(m, X))), 0.0, 1.0)
    catch
        γ = _fit_weighted_binomial_glm(X, G, ones(Float64, n); ridge = 1e-6)
        _expit_stable.(X * γ)
    end
    p_hat = clamp.(p_raw, clip, 1.0 - clip)
    return p_raw, p_hat
end

"""
    _dr_did_panel(G, ΔY, X; level=0.95, clip=1e-3) -> NamedTuple

Sant'Anna & Zhao (2020, *Journal of Econometrics*, doi:10.1016/j.jeconom.2020.06.003,
Theorem 1) locally efficient doubly robust ATT estimator for two-period panel data.
Uses OLS on control outcome changes ``\\Delta Y`` and logistic propensity weights
``\\hat{p}(X)`` with Hájek normalisation and full influence-function variance.

With a single treated or a single control unit that arm's variance is not estimable,
so `se`, `ci_lower`, `ci_upper` and `ic` are `NaN`.
"""
function _dr_did_panel(
    G::Vector{Float64},
    ΔY::Vector{Float64},
    X::Matrix{Float64};
    level::Float64 = 0.95,
    clip::Float64 = 1e-3,
)
    n = length(G)
    length(ΔY) == n || throw(DimensionMismatch("ΔY length $(length(ΔY)) != G length $n"))
    size(X, 1) == n || throw(DimensionMismatch("X rows $(size(X, 1)) != G length $n"))
    0.0 < level < 1.0 || throw(ArgumentError("level must lie strictly between 0 and 1, got $level"))
    0.0 < clip < 0.5 || throw(ArgumentError("clip must lie strictly between 0 and 0.5, got $clip"))

    treat_idx = findall(==(1.0), G)
    ctrl_idx = findall(==(0.0), G)
    !isempty(treat_idx) || throw(ArgumentError("DR-DiD requires at least one treated unit"))
    !isempty(ctrl_idx) || throw(ArgumentError("DR-DiD requires at least one control unit"))
    length(treat_idx) + length(ctrl_idx) == n ||
        throw(ArgumentError("treatment group indicator must be 0.0 or 1.0"))

    # Control outcome regression m̂₀(X) = Ê[ΔY | G=0, X]
    X_ctrl = X[ctrl_idx, :]
    ΔY_ctrl = ΔY[ctrl_idx]
    β0 = _fit_weighted_gaussian_glm(X_ctrl, ΔY_ctrl, ones(Float64, length(ctrl_idx)))
    m0 = X * β0

    # Propensity score p̂(X) = P̂(G=1 | X), clamped to [clip, 1 - clip]
    p_raw, p_hat = _did_fit_logistic(X, G; clip = clip)

    # Hájek weights and DR ATT
    g_bar = length(treat_idx) / n
    w1 = G ./ g_bar
    r = (p_hat .* (1.0 .- G)) ./ (1.0 .- p_hat)
    r_bar = mean(r)
    (isfinite(r_bar) && r_bar > 0.0) ||
        error("DR-DiD control propensity weights sum to zero")
    w0 = r ./ r_bar

    resid = ΔY .- m0
    tau1 = mean(w1 .* resid)
    tau0 = mean(w0 .* resid)
    att = tau1 - tau0

    # Influence function (Sant'Anna & Zhao 2020, Theorem 1):
    # direct Hájek score + OLS outcome nuisance projection + logistic propensity projection.
    psi_main = w1 .* (resid .- tau1) .- w0 .* (resid .- tau0)

    A_ols = (transpose(X_ctrl) * X_ctrl) ./ n
    g_ols = vec(transpose(X) * (w1 .- w0)) ./ n
    λ_ols = _did_safe_solve_sym(A_ols, g_ols)
    psi_beta = -((1.0 .- G) .* resid) .* (X * λ_ols)

    w_ps = p_raw .* (1.0 .- p_raw)
    A_ps = (transpose(X) * (w_ps .* X)) ./ n
    # The clipped odds are locally constant outside the interior.
    active_ps = (clip .< p_raw) .& (p_raw .< 1.0 - clip)
    g_ps = vec(transpose(X) * (active_ps .* w0 .* (resid .- tau0))) ./ n
    λ_ps = _did_safe_solve_sym(A_ps, g_ps)
    eta_gamma = -((G .- p_raw) .* (X * λ_ps))

    ic = psi_main .+ psi_beta .+ eta_gamma
    ic .-= mean(ic)
    # A lone unit's residual cancels in its own arm, which would understate the variance.
    if length(treat_idx) < 2 || length(ctrl_idx) < 2
        fill!(ic, NaN)
    end

    se = sqrt(sum(abs2, ic) / n^2)
    ci_lower, ci_upper = wald_ci(att, se; alpha = 1.0 - level)

    return (
        att = att,
        estimate = att,
        se = se,
        ci_lower = ci_lower,
        ci_upper = ci_upper,
        n_treated = length(treat_idx),
        n_control = length(ctrl_idx),
        ic = ic,
        method = :dr_did,
    )
end

function _validate_did_covariates(df::AbstractDataFrame, covariates::AbstractVector{Symbol})
    missing_cols = [c for c in covariates if !hasproperty(df, c)]
    isempty(missing_cols) || throw(ArgumentError(
        "missing covariate column(s): $(join(string.(missing_cols), ", "))",
    ))
    return collect(Symbol, covariates)
end

"""
    run_did_2x2(df; unit=:unit, time=:time, treatment=:treat, outcome=:Y, covariates=Symbol[], level=0.95) -> NamedTuple

2×2 difference-in-differences estimator for panel data with two periods.

When `covariates` is empty (the default), computes the classic unconditional 2×2 DiD
estimator assuming unconditional parallel trends, returning
`(att, se, ci_lower, ci_upper, n_treated, n_control)`.

When `covariates` is non-empty, computes the doubly robust covariate-conditional
panel DiD estimator of Sant'Anna & Zhao (2020, *Journal of Econometrics*,
doi:10.1016/j.jeconom.2020.06.003, Theorem 1) using baseline covariates at the
pre-treatment period, returning `(att, estimate, se, ci_lower, ci_upper, n_treated,
n_control, ic, method = :dr_did)`.

With a single treated or a single control unit, both estimators return the point
estimate with `se`, `ci_lower` and `ci_upper` set to `NaN`: the variation between
units in that arm cannot be estimated.
"""
function run_did_2x2(
    df::AbstractDataFrame;
    unit::Symbol = :unit,
    time::Symbol = :time,
    treatment::Symbol = :treat,
    outcome::Symbol = :Y,
    covariates::AbstractVector{Symbol} = Symbol[],
    level::Float64 = 0.95,
)
    0.0 < level < 1.0 || throw(ArgumentError("level must lie strictly between 0 and 1, got $level"))
    times = sort(unique(df[!, time]))
    length(times) == 2 || error("run_did_2x2 requires exactly 2 time periods, got $(length(times))")
    t_pre, t_post = times

    pre = df[df[!, time] .== t_pre, :]
    post = df[df[!, time] .== t_post, :]

    treated_units = unique(pre[pre[!, treatment] .== 1.0, unit])
    control_units = unique(pre[pre[!, treatment] .== 0.0, unit])

    if isempty(covariates)
        y_pre_t = mean(pre[in.(pre[!, unit], Ref(Set(treated_units))), outcome])
        y_post_t = mean(post[in.(post[!, unit], Ref(Set(treated_units))), outcome])
        y_pre_c = mean(pre[in.(pre[!, unit], Ref(Set(control_units))), outcome])
        y_post_c = mean(post[in.(post[!, unit], Ref(Set(control_units))), outcome])

        att = (y_post_t - y_pre_t) - (y_post_c - y_pre_c)

        # Cluster-robust SE (unit-level)
        n_t = length(treated_units)
        n_c = length(control_units)
        ΔY_t = Float64[]
        for u in treated_units
            y_pre_u = only(pre[pre[!, unit] .== u, outcome])
            y_post_u = only(post[post[!, unit] .== u, outcome])
            push!(ΔY_t, y_post_u - y_pre_u)
        end
        ΔY_c = Float64[]
        for u in control_units
            y_pre_u = only(pre[pre[!, unit] .== u, outcome])
            y_post_u = only(post[post[!, unit] .== u, outcome])
            push!(ΔY_c, y_post_u - y_pre_u)
        end
        var_t = n_t > 1 ? var(ΔY_t) / n_t : NaN
        var_c = n_c > 1 ? var(ΔY_c) / n_c : NaN
        se = sqrt(var_t + var_c)
        z = level == 0.95 ? 1.96 : quantile(Normal(0, 1), 1.0 - (1.0 - level) / 2.0)
        ci_lower = att - z * se
        ci_upper = att + z * se

        return (att = att, se = se, ci_lower = ci_lower, ci_upper = ci_upper,
                n_treated = n_t, n_control = n_c)
    end

    cov_list = _validate_did_covariates(df, covariates)
    !isempty(treated_units) || throw(ArgumentError("run_did_2x2 requires at least one treated unit"))
    !isempty(control_units) || throw(ArgumentError("run_did_2x2 requires at least one control unit"))
    isempty(intersect(Set(treated_units), Set(control_units))) ||
        throw(ArgumentError("treated and control units must be disjoint"))

    U = eltype(df[!, unit])
    pre_row_by_unit = Dict{U, Int}()
    for idx in axes(pre, 1)
        u = pre[idx, unit]
        haskey(pre_row_by_unit, u) && throw(ArgumentError("duplicate pre-period row for unit $u"))
        pre_row_by_unit[u] = idx
    end
    post_row_by_unit = Dict{U, Int}()
    for idx in axes(post, 1)
        u = post[idx, unit]
        haskey(post_row_by_unit, u) && throw(ArgumentError("duplicate post-period row for unit $u"))
        post_row_by_unit[u] = idx
    end

    units = vcat(treated_units, control_units)
    n_u = length(units)
    pre_rows = Vector{Int}(undef, n_u)
    ΔY = Vector{Float64}(undef, n_u)
    for (i, u) in enumerate(units)
        haskey(pre_row_by_unit, u) || throw(ArgumentError("unit $u missing from pre-period"))
        haskey(post_row_by_unit, u) || throw(ArgumentError("unit $u missing from post-period"))
        r_pre = pre_row_by_unit[u]
        r_post = post_row_by_unit[u]
        pre_rows[i] = r_pre
        ΔY[i] = Float64(post[r_post, outcome]) - Float64(pre[r_pre, outcome])
    end

    G = vcat(ones(Float64, length(treated_units)), zeros(Float64, length(control_units)))
    X = covariate_design_matrix(pre[pre_rows, :], cov_list)
    return _dr_did_panel(G, ΔY, X; level = level)
end

"""
    run_did_staggered(df; unit=:unit, time=:time, treatment=:treat, outcome=:Y, cohort=:cohort, covariates=Symbol[], level=0.95, control_group=:never_treated) -> DataFrame

Staggered difference-in-differences using cohort-time group ATTs (Callaway & Sant'Anna 2021,
*Journal of Econometrics*, doi:10.1016/j.jeconom.2020.12.001).

For each treatment cohort `g` and post-treatment period `t`, estimates ``ATT(g, t)``
against either `:never_treated` units (default) or `:not_yet_treated` units (units whose
first treatment period strictly exceeds `t`, plus never-treated units).

When `covariates` is empty (default) and `control_group === :never_treated`, uses the
unconditional 2×2 comparison and returns `cohort`, `time`, `att`, `se`, `n_treated`,
`n_control`. When `covariates` is non-empty, applies Sant'Anna & Zhao (2020) DR-DiD at
each `(g, t)` cell using baseline covariates measured at `g`'s pre-treatment period,
additionally returning `ci_lower`, `ci_upper`, and `method = :dr_did`. Unit-level
influence contributions are always attached in metadata for [`aggregate_did`](@ref).
A cell with a single treated or a single control unit has `NaN` uncertainty.
"""
function run_did_staggered(
    df::AbstractDataFrame;
    unit::Symbol = :unit,
    time::Symbol = :time,
    treatment::Symbol = :treat,
    outcome::Symbol = :Y,
    cohort::Symbol = :cohort,
    covariates::AbstractVector{Symbol} = Symbol[],
    level::Float64 = 0.95,
    control_group::Symbol = :never_treated,
)
    0.0 < level < 1.0 || throw(ArgumentError("level must lie strictly between 0 and 1, got $level"))
    control_group in (:never_treated, :not_yet_treated) || throw(ArgumentError(
        "control_group must be :never_treated or :not_yet_treated, got :$control_group",
    ))
    cov_list = isempty(covariates) ? Symbol[] : _validate_did_covariates(df, covariates)

    cohorts = sort(unique(df[df[!, cohort] .!= "never", cohort]))
    times = sort(unique(df[!, time]))
    never_units = unique(df[df[!, cohort] .== "never", unit])
    if control_group === :never_treated && isempty(never_units)
        throw(ArgumentError(
            "no never-treated units found; pass control_group = :not_yet_treated or include a \"never\" cohort",
        ))
    end

    unit_ids = unique(df[!, unit])
    unit_index = Dict(value => i for (i, value) in enumerate(unit_ids))
    ψ_cols = Vector{Vector{Float64}}()

    # Single-pass O(N) lookup of (unit, time) -> mean(outcome) and first row index
    u_col = df[!, unit]
    t_col = df[!, time]
    y_col = df[!, outcome]
    ut_sums = Dict{Tuple{eltype(u_col), eltype(t_col)}, Float64}()
    ut_counts = Dict{Tuple{eltype(u_col), eltype(t_col)}, Int}()
    ut_first_row = Dict{Tuple{eltype(u_col), eltype(t_col)}, Int}()
    for idx in eachindex(u_col)
        key = (u_col[idx], t_col[idx])
        ut_sums[key] = get(ut_sums, key, 0.0) + Float64(y_col[idx])
        ut_counts[key] = get(ut_counts, key, 0) + 1
        if !haskey(ut_first_row, key)
            ut_first_row[key] = idx
        end
    end
    ut_mean(u, t) = ut_sums[(u, t)] / ut_counts[(u, t)]

    cohort_units = Dict{eltype(cohorts), Vector{eltype(u_col)}}()
    first_treat_by_cohort = Dict{eltype(cohorts), eltype(t_col)}()
    for g in cohorts
        g_units = unique(df[df[!, cohort] .== g, unit])
        cohort_units[g] = g_units
        g_set = Set(g_units)
        g_data = df[in.(u_col, Ref(g_set)), :]
        first_treat_by_cohort[g] = minimum(g_data[g_data[!, treatment] .== 1.0, time])
    end

    use_dr = !isempty(cov_list)
    results = Dict{String, Any}[]
    for g in cohorts
        g_units = cohort_units[g]
        first_treat_t = first_treat_by_cohort[g]
        pre_candidates = [tp for tp in times if tp < first_treat_t]
        isempty(pre_candidates) && continue
        pre_t = maximum(pre_candidates)

        n_g = length(g_units)
        for t in times
            t >= first_treat_t || continue
            ctrl_units = if control_group === :never_treated
                never_units
            else
                nyt = copy(never_units)
                for g2 in cohorts
                    if first_treat_by_cohort[g2] > t
                        append!(nyt, cohort_units[g2])
                    end
                end
                nyt
            end
            isempty(ctrl_units) && continue
            n_c = length(ctrl_units)

            if !use_dr
                ΔY_g = [ut_mean(u, t) - ut_mean(u, pre_t) for u in g_units]
                ΔY_c = [ut_mean(u, t) - ut_mean(u, pre_t) for u in ctrl_units]
                mean_g = mean(ΔY_g)
                mean_c = mean(ΔY_c)
                att_gt = mean_g - mean_c

                v_g = n_g > 1 ? var(ΔY_g) / n_g : NaN
                v_c = n_c > 1 ? var(ΔY_c) / n_c : NaN
                se = sqrt(v_g + v_c)

                ψ = zeros(length(unit_ids))
                correction_g = n_g > 1 ? sqrt(n_g / (n_g - 1)) : NaN
                correction_c = n_c > 1 ? sqrt(n_c / (n_c - 1)) : NaN
                for (i, u) in enumerate(g_units)
                    ψ[unit_index[u]] = correction_g * (ΔY_g[i] - mean_g) / n_g
                end
                for (i, u) in enumerate(ctrl_units)
                    ψ[unit_index[u]] = -correction_c * (ΔY_c[i] - mean_c) / n_c
                end
                push!(ψ_cols, ψ)

                row = Dict{String, Any}(
                    "cohort" => g, "time" => t, "att" => att_gt, "se" => se,
                    "n_treated" => n_g, "n_control" => n_c,
                )
                if control_group !== :never_treated
                    z = quantile(Normal(0, 1), 1.0 - (1.0 - level) / 2.0)
                    row["ci_lower"] = att_gt - z * se
                    row["ci_upper"] = att_gt + z * se
                end
                push!(results, row)
            else
                sub_units = vcat(g_units, ctrl_units)
                n_sub = length(sub_units)
                pre_rows = Vector{Int}(undef, n_sub)
                ΔY = Vector{Float64}(undef, n_sub)
                for (k, u) in enumerate(sub_units)
                    haskey(ut_first_row, (u, pre_t)) ||
                        throw(ArgumentError("unit $u missing observation at pre-period $pre_t"))
                    haskey(ut_sums, (u, t)) ||
                        throw(ArgumentError("unit $u missing observation at period $t"))
                    pre_rows[k] = ut_first_row[(u, pre_t)]
                    ΔY[k] = ut_mean(u, t) - ut_mean(u, pre_t)
                end
                G = vcat(ones(Float64, n_g), zeros(Float64, n_c))
                X = covariate_design_matrix(df[pre_rows, :], cov_list)
                cell = _dr_did_panel(G, ΔY, X; level = level)

                ψ = zeros(length(unit_ids))
                for (k, u) in enumerate(sub_units)
                    ψ[unit_index[u]] = cell.ic[k] / n_sub
                end
                push!(ψ_cols, ψ)

                push!(results, Dict{String, Any}(
                    "cohort" => g, "time" => t, "att" => cell.att, "se" => cell.se,
                    "ci_lower" => cell.ci_lower, "ci_upper" => cell.ci_upper,
                    "n_treated" => n_g, "n_control" => n_c, "method" => :dr_did,
                ))
            end
        end
    end

    isempty(results) && throw(ArgumentError("no valid post-treatment cohort-time cells found"))
    cell_influence = reduce(hcat, ψ_cols)
    result = DataFrame(results)
    metadata!(result, "causal_targeted_did_unit_influence", (
        unit_ids = unit_ids,
        influence = cell_influence,
        cell_keys = collect(zip(result.cohort, result.time)),
    ); style = :note)
    return result
end

"""
    aggregate_did(res::DataFrame) -> NamedTuple

Simple equal-weight ATT from staggered DiD results. When produced by
[`run_did_staggered`](@ref), the standard error uses its full unit-level
influence covariance, including shared never-treated controls. Cell-only tables
report unavailable uncertainty. `independence_se` retains the historical
independence approximation as a diagnostic only. If any cell has a single treated
or control unit, `se` is `NaN` and `covariance_status` is `:unavailable`.
"""
function aggregate_did(res::DataFrame)
    nrow(res) > 0 || throw(ArgumentError("cannot aggregate an empty DiD result"))
    att = mean(res.att)
    influence_meta = metadata(res, "causal_targeted_did_unit_influence", nothing)
    if influence_meta === nothing
        independence_se = sqrt(mean(res.se .^ 2) / nrow(res))
        return (
            att = att, se = NaN, independence_se = independence_se, n_cells = nrow(res),
            covariance = nothing, covariance_status = :unavailable,
        )
    end
    indices = Int[]
    for key in zip(res.cohort, res.time)
        index = findfirst(isequal(key), influence_meta.cell_keys)
        index === nothing && throw(ArgumentError("DiD cell is absent from its influence metadata"))
        push!(indices, index)
    end
    contributions = influence_meta.influence[:, indices]
    covariance = transpose(contributions) * contributions
    weights = fill(1 / nrow(res), nrow(res))
    se = sqrt(max(dot(weights, covariance * weights), 0.0))
    return (
        att = att, se = se, n_cells = nrow(res),
        covariance = covariance,
        covariance_status = isfinite(se) ? :available : :unavailable,
    )
end
