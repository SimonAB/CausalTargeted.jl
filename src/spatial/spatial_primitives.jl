# SPDX-License-Identifier: MIT

"""
Spatial basis, spatial-block cross-validation, Conley spatial HAC variance,
and Moran's I autocorrelation diagnostics in pure Julia (zero extra hard deps).

Primary references:
- Conley, T. G. (1999). GMM estimation with cross sectional dependence.
  *Journal of Econometrics*, 92(1), 1–45. doi:10.1016/S0304-4076(98)00084-0
- Cliff, A. D., & Ord, J. K. (1981). *Spatial Processes: Models & Applications*. Pion.
- Roberts, D. R., Bahn, V., Ciuti, S., et al. (2017). Cross-validation strategies
  for data with temporal, spatial, hierarchical, or phylogenetic structure.
  *Ecography*, 40(8), 913–929. doi:10.1111/ecog.02881
"""

const _EARTH_RADIUS_KM = 6371.0088

"""
    SpatialBasisSpec

Fitted radial/thin-plate spline spatial basis specification storing coordinate
standardisation parameters, knot locations, kernel choice, distance metric
(`:euclidean` or `:haversine`), and bandwidth. Use [`spatial_basis`](@ref) to
construct and [`transform_spatial_basis`](@ref) to evaluate on new coordinates
without train/test leakage.
"""
struct SpatialBasisSpec
    kernel::Symbol
    metric::Symbol
    center::Vector{Float64}
    scale::Vector{Float64}
    knots::Matrix{Float64}
    bandwidth::Float64
    lon_ref_rad::Float64
    lat_ref_rad::Float64
end

function _validate_spatial_metric(metric::Symbol, d::Int)
    metric in (:euclidean, :haversine) ||
        throw(ArgumentError("metric must be :euclidean or :haversine; got :$metric"))
    metric === :haversine && d != 2 &&
        throw(ArgumentError("metric=:haversine requires 2 coordinate columns (lon, lat in degrees); got $d"))
    return metric
end

"""Validate `(lon, lat)` degrees and compute `n × m` great-circle distances in km."""
function _pairwise_haversine(A::Matrix{Float64}, B::Matrix{Float64})
    n, d = size(A)
    m = size(B, 1)
    (d == 2 && size(B, 2) == 2) ||
        throw(DimensionMismatch("haversine distance requires 2 columns (lon, lat in degrees)"))
    @inbounds for i in 1:n
        (-90.0 <= A[i, 2] <= 90.0) || throw(ArgumentError("latitude $(A[i, 2]) out of [-90, 90] at row $i"))
    end
    @inbounds for j in 1:m
        (-90.0 <= B[j, 2] <= 90.0) || throw(ArgumentError("latitude $(B[j, 2]) out of [-90, 90] at row $j"))
    end
    deg2rad_c = π / 180.0
    D = Matrix{Float64}(undef, n, m)
    @inbounds for j in 1:m
        λ2 = B[j, 1] * deg2rad_c
        φ2 = B[j, 2] * deg2rad_c
        cosφ2 = cos(φ2)
        for i in 1:n
            λ1 = A[i, 1] * deg2rad_c
            φ1 = A[i, 2] * deg2rad_c
            sφ = sin(0.5 * (φ2 - φ1))
            sλ = sin(0.5 * (λ2 - λ1))
            h = clamp(sφ * sφ + cos(φ1) * cosφ2 * sλ * sλ, 0.0, 1.0)
            D[i, j] = 2.0 * _EARTH_RADIUS_KM * asin(sqrt(h))
        end
    end
    return D
end

function _pairwise_distance(A::Matrix{Float64}, B::Matrix{Float64}, metric::Symbol)
    return metric === :haversine ? _pairwise_haversine(A, B) : _pairwise_euclidean(A, B)
end

"""Project `(lon, lat)` degrees to local tangent-plane `(east_km, north_km)` around `(lon_ref_rad, lat_ref_rad)`."""
function _project_tangent_km(S::Matrix{Float64}, lon_ref_rad::Float64, lat_ref_rad::Float64)
    n = size(S, 1)
    deg2rad_c = π / 180.0
    cos_ref = cos(lat_ref_rad)
    P = Matrix{Float64}(undef, n, 2)
    @inbounds for i in 1:n
        (-90.0 <= S[i, 2] <= 90.0) || throw(ArgumentError("latitude $(S[i, 2]) out of [-90, 90] at row $i"))
        P[i, 1] = _EARTH_RADIUS_KM * cos_ref * (S[i, 1] * deg2rad_c - lon_ref_rad)
        P[i, 2] = _EARTH_RADIUS_KM * (S[i, 2] * deg2rad_c - lat_ref_rad)
    end
    return P
end

"""Extract an `n × d` finite `Matrix{Float64}` of spatial coordinates."""
function _extract_coords(df::AbstractDataFrame, coords)
    cols = coords isa Symbol ? [coords] : collect(Symbol, coords)
    isempty(cols) && throw(ArgumentError("coords must name at least one coordinate column"))
    _validate_requested_columns(df, cols)
    n = nrow(df)
    d = length(cols)
    S = Matrix{Float64}(undef, n, d)
    for (j, col) in enumerate(cols)
        v = df[!, col]
        for i in 1:n
            val = v[i]
            (ismissing(val) || !(val isa Real) || !isfinite(Float64(val))) &&
                throw(ArgumentError("coordinate column :$col contains missing or non-finite value at row $i"))
            S[i, j] = Float64(val)
        end
    end
    return S
end

function _extract_coords(S::AbstractMatrix{<:Real})
    n, d = size(S)
    (n > 0 && d > 0) || throw(ArgumentError("coordinate matrix must be non-empty"))
    out = Matrix{Float64}(undef, n, d)
    @inbounds for j in 1:d, i in 1:n
        v = Float64(S[i, j])
        isfinite(v) || throw(ArgumentError("coordinate matrix contains non-finite value at ($i, $j)"))
        out[i, j] = v
    end
    return out
end

"""Pairwise Euclidean distance matrix (`n × m`) between rows of `A` and `B`."""
function _pairwise_euclidean(A::Matrix{Float64}, B::Matrix{Float64})
    n, d = size(A)
    m = size(B, 1)
    size(B, 2) == d || throw(DimensionMismatch("coordinate dimensions $(size(A, 2)) and $(size(B, 2)) differ"))
    D = Matrix{Float64}(undef, n, m)
    @inbounds for j in 1:m, i in 1:n
        s = 0.0
        for k in 1:d
            δ = A[i, k] - B[j, k]
            s += δ * δ
        end
        D[i, j] = sqrt(s)
    end
    return D
end

"""Deterministic farthest-point knot selection covering the spatial domain."""
function _select_farthest_knots(S::Matrix{Float64}, n_knots::Int)
    n, d = size(S)
    k = min(n_knots, n)
    chosen = Vector{Int}(undef, k)
    # Start from the point closest to the centroid for determinism.
    best_first = 1
    best_d2 = Inf
    @inbounds for i in 1:n
        d2 = 0.0
        for j in 1:d
            d2 += S[i, j] * S[i, j]
        end
        if d2 < best_d2
            best_d2 = d2
            best_first = i
        end
    end
    chosen[1] = best_first
    min_d2 = fill(Inf, n)
    @inbounds for step in 2:k
        prev = chosen[step - 1]
        far_idx = 1
        far_val = -1.0
        for i in 1:n
            d2 = 0.0
            for j in 1:d
                δ = S[i, j] - S[prev, j]
                d2 += δ * δ
            end
            if d2 < min_d2[i]
                min_d2[i] = d2
            end
            if min_d2[i] > far_val
                far_val = min_d2[i]
                far_idx = i
            end
        end
        chosen[step] = far_idx
    end
    return S[chosen, :]
end

function _default_spatial_bandwidth(S::Matrix{Float64}; k_nn::Int = 3, metric::Symbol = :euclidean)
    n = size(S, 1)
    n <= 1 && return 1.0
    D = _pairwise_distance(S, S, metric)
    k = min(k_nn, n - 1)
    kth = Vector{Float64}(undef, n)
    row = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        for j in 1:n
            row[j] = i == j ? Inf : D[i, j]
        end
        partialsort!(row, 1:k)
        kth[i] = row[k]
    end
    med = median(kth)
    return med > 0.0 ? 2.0 * med : 1.0
end

"""
    spatial_basis(coords; n_knots=nothing, kernel=:tps, bandwidth=nothing, metric=:euclidean) -> (Matrix{Float64}, SpatialBasisSpec)

Construct a spatial basis matrix ``[1, \\tilde{s}_1, \\dots, \\tilde{s}_d, \\phi(\\|\\tilde{s} - \\kappa_1\\|), \\dots, \\phi(\\|\\tilde{s} - \\kappa_K\\|)]``
from an `n × d` coordinate matrix `coords` (standardised internally).

- `kernel = :tps` (default): thin-plate spline radial basis (``r^2 \\log r`` in
  2D, ``r^3`` in 1D/3D+).
- `kernel = :rbf`: Gaussian radial basis ``\\exp(-r^2 / (2 h^2))``.
- `metric = :euclidean` (default, for projected GIS coordinates) or `:haversine`
  (for 2-column WGS84 `(lon, lat)` decimal degrees, projected internally to a
  local tangent plane in km before standardisation).
- `n_knots`: number of farthest-point spatial knots (defaults to
  ``\\min(40, \\max(6, \\lfloor n / 5 \\rfloor))``).

Returns `(B, spec)` where `spec` can be passed to [`transform_spatial_basis`](@ref)
to evaluate the same basis on held-out coordinates without leakage.
"""
function spatial_basis(
    coords::AbstractMatrix{<:Real};
    n_knots::Union{Nothing, Int} = nothing,
    kernel::Symbol = :tps,
    bandwidth::Union{Nothing, Real} = nothing,
    metric::Symbol = :euclidean,
)
    kernel in (:tps, :rbf) || throw(ArgumentError("kernel must be :tps or :rbf; got :$kernel"))
    S_raw = _extract_coords(coords)
    n, d = size(S_raw)
    _validate_spatial_metric(metric, d)
    lon_ref = metric === :haversine ? mean(@view S_raw[:, 1]) * (π / 180.0) : 0.0
    lat_ref = metric === :haversine ? mean(@view S_raw[:, 2]) * (π / 180.0) : 0.0
    S = metric === :haversine ? _project_tangent_km(S_raw, lon_ref, lat_ref) : S_raw
    center = vec(mean(S; dims = 1))
    scale = [let s = std(@view S[:, j]); (isfinite(s) && s > 1e-12) ? s : 1.0 end for j in 1:d]
    S_std = similar(S)
    @inbounds for j in 1:d, i in 1:n
        S_std[i, j] = (S[i, j] - center[j]) / scale[j]
    end
    k = n_knots === nothing ? min(40, max(6, div(n, 5))) : n_knots
    k = max(1, min(k, n))
    knots = _select_farthest_knots(S_std, k)
    bw = bandwidth === nothing ? _default_spatial_bandwidth(S_std; k_nn = min(5, max(1, n - 1))) : Float64(bandwidth)
    bw > 0 || throw(ArgumentError("bandwidth must be positive; got $bw"))
    spec = SpatialBasisSpec(kernel, metric, center, scale, knots, bw, lon_ref, lat_ref)
    return transform_spatial_basis(spec, S_raw), spec
end

"""
    transform_spatial_basis(spec::SpatialBasisSpec, coords) -> Matrix{Float64}

Evaluate a fitted [`SpatialBasisSpec`](@ref) on new coordinates `coords` (`m × d`).
"""
function transform_spatial_basis(spec::SpatialBasisSpec, coords::AbstractMatrix{<:Real})
    S_raw = _extract_coords(coords)
    m, d = size(S_raw)
    d == length(spec.center) ||
        throw(DimensionMismatch("expected $(length(spec.center)) coordinate columns, got $d"))
    S = spec.metric === :haversine ? _project_tangent_km(S_raw, spec.lon_ref_rad, spec.lat_ref_rad) : S_raw
    S_std = similar(S)
    @inbounds for j in 1:d, i in 1:m
        S_std[i, j] = (S[i, j] - spec.center[j]) / spec.scale[j]
    end
    D = _pairwise_euclidean(S_std, spec.knots)
    k = size(spec.knots, 1)
    B = Matrix{Float64}(undef, m, 1 + d + k)
    @inbounds for i in 1:m
        B[i, 1] = 1.0
        for j in 1:d
            B[i, 1 + j] = S_std[i, j]
        end
    end
    if spec.kernel === :tps
        if d == 2
            @inbounds for j in 1:k, i in 1:m
                r = D[i, j]
                B[i, 1 + d + j] = r > 0.0 ? (r * r * log(r)) : 0.0
            end
        else
            @inbounds for j in 1:k, i in 1:m
                r = D[i, j]
                B[i, 1 + d + j] = r * r * r
            end
        end
    else
        inv_2h2 = 1.0 / (2.0 * spec.bandwidth * spec.bandwidth)
        @inbounds for j in 1:k, i in 1:m
            r = D[i, j]
            B[i, 1 + d + j] = exp(-r * r * inv_2h2)
        end
    end
    return B
end

"""
    spatial_block_folds(coords, K; max_iter=25) -> Vector{Vector{Int}}

Partition `n` spatial locations into `K` contiguous spatial-block folds via
farthest-point-initialised k-means on standardised coordinates (Roberts et al.,
2017, doi:10.1111/ecog.02881). Guarantees `K` non-empty, disjoint folds covering
`1:n`.
"""
function spatial_block_folds(
    coords::AbstractMatrix{<:Real},
    K::Int;
    max_iter::Int = 25,
    metric::Symbol = :euclidean,
)
    S_raw = _extract_coords(coords)
    n, d = size(S_raw)
    _validate_spatial_metric(metric, d)
    K >= 2 || throw(ArgumentError("K must be ≥ 2; got $K"))
    K <= n || throw(ArgumentError("K ($K) cannot exceed number of observations ($n)"))
    S = if metric === :haversine
        _project_tangent_km(S_raw, mean(@view S_raw[:, 1]) * (π / 180.0), mean(@view S_raw[:, 2]) * (π / 180.0))
    else
        S_raw
    end
    center = vec(mean(S; dims = 1))
    scale = [let s = std(@view S[:, j]); (isfinite(s) && s > 1e-12) ? s : 1.0 end for j in 1:d]
    S_std = similar(S)
    @inbounds for j in 1:d, i in 1:n
        S_std[i, j] = (S[i, j] - center[j]) / scale[j]
    end
    centroids = _select_farthest_knots(S_std, K)
    assign = ones(Int, n)
    counts = zeros(Int, K)
    sums = zeros(Float64, K, d)
    for _ in 1:max_iter
        changed = false
        @inbounds for i in 1:n
            best_c = 1
            best_d2 = Inf
            for c in 1:K
                d2 = 0.0
                for j in 1:d
                    δ = S_std[i, j] - centroids[c, j]
                    d2 += δ * δ
                end
                if d2 < best_d2
                    best_d2 = d2
                    best_c = c
                end
            end
            if assign[i] != best_c
                assign[i] = best_c
                changed = true
            end
        end
        fill!(counts, 0)
        fill!(sums, 0.0)
        @inbounds for i in 1:n
            c = assign[i]
            counts[c] += 1
            for j in 1:d
                sums[c, j] += S_std[i, j]
            end
        end
        @inbounds for c in 1:K
            if counts[c] > 0
                inv_c = 1.0 / counts[c]
                for j in 1:d
                    centroids[c, j] = sums[c, j] * inv_c
                end
            end
        end
        !changed && break
    end
    folds = [Int[] for _ in 1:K]
    for i in 1:n
        push!(folds[assign[i]], i)
    end
    # Ensure no fold is empty by splitting the largest fold if needed.
    for c in 1:K
        if isempty(folds[c])
            _, biggest = findmax(length.(folds))
            push!(folds[c], pop!(folds[biggest]))
        end
    end
    return folds
end

function spatial_block_folds(df::AbstractDataFrame, coords, K::Int; max_iter::Int = 25, metric::Symbol = :euclidean)
    return spatial_block_folds(_extract_coords(df, coords), K; max_iter = max_iter, metric = metric)
end

"""
    spatial_hac_variance(ic, coords; bandwidth=nothing, kernel=:bartlett) -> NamedTuple

Conley (1999) spatial heteroskedasticity and autocorrelation consistent (SHAC)
variance estimator for an influence-function vector `ic` at coordinates `coords`:

``\\widehat{V}_{\\text{HAC}} = \\frac{1}{n^2} \\sum_{i=1}^n \\sum_{j=1}^n K\\!\\left(\\frac{\\|s_i - s_j\\|}{h}\\right) \\psi_i \\psi_j``

- `kernel`: `:bartlett` (``\\max(0, 1 - d/h)``), `:uniform` (``\\mathbf{1}[d \\le h]``),
  or `:gaussian` (``\\exp(-d^2 / (2 h^2))``).
- `bandwidth`: spatial cutoff/scale ``h`` (defaults to ``2 \\times`` median 3-NN distance).
- If finite-sample kernel weighting yields a variance below the i.i.d. EIF variance
  (possible for `:uniform` or small-sample `:bartlett`), floors at the i.i.d. variance
  and reports `psd_floored = true`.

Returns `(variance, se, variance_iid, se_iid, bandwidth, kernel, effective_neighbours, psd_floored)`.

# References
- Conley, T. G. (1999). *Journal of Econometrics*, 92(1), 1–45.
  doi:10.1016/S0304-4076(98)00084-0
"""
function spatial_hac_variance(
    ic::AbstractVector{<:Real},
    coords::AbstractMatrix{<:Real};
    bandwidth::Union{Nothing, Real} = nothing,
    kernel::Symbol = :bartlett,
    metric::Symbol = :euclidean,
)
    kernel in (:bartlett, :uniform, :gaussian) ||
        throw(ArgumentError("kernel must be :bartlett, :uniform, or :gaussian; got :$kernel"))
    S = _extract_coords(coords)
    n, d = size(S)
    _validate_spatial_metric(metric, d)
    length(ic) == n || throw(DimensionMismatch("length(ic) ($(length(ic))) ≠ size(coords, 1) ($n)"))
    n >= 2 || throw(ArgumentError("need at least 2 observations for spatial_hac_variance"))
    ψ = Float64.(ic) .- mean(Float64.(ic))
    h = bandwidth === nothing ? _default_spatial_bandwidth(S; metric = metric) : Float64(bandwidth)
    h > 0 || throw(ArgumentError("bandwidth must be positive; got $h"))
    D = _pairwise_distance(S, S, metric)
    v_iid = sum(abs2, ψ) / (n * n)
    total = 0.0
    w_sum = 0.0
    @inbounds for j in 1:n
        ψj = ψ[j]
        for i in 1:n
            d = D[i, j]
            w = if kernel === :bartlett
                d < h ? (1.0 - d / h) : 0.0
            elseif kernel === :uniform
                d <= h ? 1.0 : 0.0
            else
                exp(-0.5 * (d / h)^2)
            end
            if w > 0.0
                total += w * ψ[i] * ψj
                w_sum += w
            end
        end
    end
    v_raw = total / (n * n)
    psd_floored = v_raw < v_iid
    v = psd_floored ? v_iid : v_raw
    return (
        variance = v,
        se = sqrt(v),
        variance_iid = v_iid,
        se_iid = sqrt(v_iid),
        bandwidth = h,
        kernel = kernel,
        effective_neighbours = w_sum / n,
        psd_floored = psd_floored,
    )
end

function spatial_hac_variance(
    ic::AbstractVector{<:Real},
    df::AbstractDataFrame,
    coords;
    bandwidth::Union{Nothing, Real} = nothing,
    kernel::Symbol = :bartlett,
    metric::Symbol = :euclidean,
)
    return spatial_hac_variance(
        ic, _extract_coords(df, coords);
        bandwidth = bandwidth, kernel = kernel, metric = metric,
    )
end

"""
    morans_i(x, coords; bandwidth=nothing, metric=:euclidean) -> NamedTuple

Compute global Moran's ``I`` spatial autocorrelation statistic with inverse-distance
Gaussian kernel weights ``w_{ij} = \\exp(-d(s_i, s_j)^2 / (2 h^2))`` (zero diagonal)
and analytic randomisation expectation and variance (Cliff & Ord, 1981).

Pass `metric = :haversine` for 2-column `(lon, lat)` decimal degrees (distances
and `bandwidth` in km). Returns `(I, expected, variance, z, p_value, bandwidth)`.
"""
function morans_i(
    x::AbstractVector{<:Real},
    coords::AbstractMatrix{<:Real};
    bandwidth::Union{Nothing, Real} = nothing,
    metric::Symbol = :euclidean,
)
    S = _extract_coords(coords)
    n, d = size(S)
    _validate_spatial_metric(metric, d)
    length(x) == n || throw(DimensionMismatch("length(x) ($(length(x))) ≠ size(coords, 1) ($n)"))
    n >= 3 || throw(ArgumentError("need at least 3 observations for morans_i"))
    h = bandwidth === nothing ? _default_spatial_bandwidth(S; metric = metric) : Float64(bandwidth)
    h > 0 || throw(ArgumentError("bandwidth must be positive; got $h"))
    D = _pairwise_distance(S, S, metric)
    z = Float64.(x) .- mean(Float64.(x))
    denom = sum(abs2, z)
    expected = -1.0 / (n - 1)
    if denom <= 1e-15
        return (I = 0.0, expected = expected, variance = 0.0, z = 0.0, p_value = 1.0, bandwidth = h)
    end
    W = zeros(Float64, n, n)
    inv_2h2 = 1.0 / (2.0 * h * h)
    S0 = 0.0
    @inbounds for j in 1:n, i in 1:n
        i == j && continue
        w = exp(-D[i, j]^2 * inv_2h2)
        W[i, j] = w
        S0 += w
    end
    if S0 <= 1e-15
        return (I = 0.0, expected = expected, variance = 0.0, z = 0.0, p_value = 1.0, bandwidth = h)
    end
    num = 0.0
    @inbounds for j in 1:n
        zj = z[j]
        for i in 1:n
            num += W[i, j] * z[i] * zj
        end
    end
    I_val = (n / S0) * (num / denom)
    # Analytic variance under randomisation (Cliff & Ord, 1981)
    S1 = 0.0
    @inbounds for j in 1:n, i in 1:n
        s = W[i, j] + W[j, i]
        S1 += s * s
    end
    S1 *= 0.5
    row_sums = vec(sum(W; dims = 2))
    col_sums = vec(sum(W; dims = 1))
    S2 = sum((row_sums[i] + col_sums[i])^2 for i in 1:n)
    b2 = n * sum(v^4 for v in z) / (denom * denom)
    n_f = Float64(n)
    t1 = n_f * ((n_f^2 - 3n_f + 3) * S1 - n_f * S2 + 3 * S0^2)
    t2 = b2 * ((n_f^2 - n_f) * S1 - 2n_f * S2 + 6 * S0^2)
    var_I = (t1 - t2) / ((n_f - 1) * (n_f - 2) * (n_f - 3) * S0^2) - expected^2
    var_I = max(var_I, 0.0)
    z_score = var_I > 0.0 ? (I_val - expected) / sqrt(var_I) : 0.0
    pval = var_I > 0.0 ? 2.0 * ccdf(Normal(), abs(z_score)) : 1.0
    return (I = I_val, expected = expected, variance = var_I, z = z_score, p_value = pval, bandwidth = h)
end

function morans_i(
    df::AbstractDataFrame,
    col::Symbol,
    coords;
    bandwidth::Union{Nothing, Real} = nothing,
    metric::Symbol = :euclidean,
)
    _validate_requested_columns(df, [col])
    return morans_i(Float64.(df[!, col]), _extract_coords(df, coords); bandwidth = bandwidth, metric = metric)
end
