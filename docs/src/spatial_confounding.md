# Spatial confounding

```@meta
CurrentModule = CausalTargeted
```

Observational data collected across space—ecological grids, field sites,
environmental epidemiology, or public-health surveys—often suffer from
**unmeasured spatial confounding**: an unobserved smooth spatial gradient
``U(s)`` (such as microclimate, soil quality, elevation, or regional
socioeconomic status) drives both the exposure ``A(s)`` and the outcome
``Y(s)``. Naive regression ignoring space is biased, while naive spatial
random effects or restricted spatial regression (RSR) can bias the treatment
effect or understate uncertainty whenever ``U(s)`` and ``A(s)`` share spatial
structure (Dupont, Wood & Augustin, 2022; Gilbert et al., 2025).

`CausalTargeted.jl` provides a pure-Julia **Spatial+ / cross-fitted spatial
double-ML** estimator alongside spatial-block cross-validation, Conley spatial
HAC variance, and spatial-scale diagnostics.

## Identification assumptions and failure modes

[`run_spatial_plus`](@ref) implements the Robinson / Spatial+ partialling-out
estimator (Dupont, Wood & Augustin, 2022, *Biometrics*,
[doi:10.1111/biom.13656](https://doi.org/10.1111/biom.13656); Gilbert, Datta,
Casey & Ogburn, 2025, *JASA*,
[doi:10.1080/01621459.2025.2454215](https://doi.org/10.1080/01621459.2025.2454215);
Chernozhukov et al., 2018, *Econometrics J.*,
[doi:10.1111/ectj.12097](https://doi.org/10.1111/ectj.12097)):

1. **Smooth confounding:** any unmeasured spatial confounder ``U(s)`` is
   smoothly captured by the penalised spatial basis ``\Phi(s)`` (thin-plate
   spline or Gaussian RBF) together with any measured `baseline` covariates ``W``.
2. **Spatial scale separation (positivity in space):** the exposure ``A(s)``
   retains independent fine-scale or non-spatial variation beyond ``\Phi(s)``
   (``R^2_{A \sim s} < 1``). If ``A(s)`` is nearly a deterministic smooth
   function of location, [`spatial_confounding_diagnostics`](@ref) flags
   `spatial_overlap_status === :collinear` and the causal effect is not
   nonparametrically separable from ``U(s)``.
3. **Infill cross-fitting and spatial HAC variance:** nuisance smooths are
   cross-fitted using infill random folds (`fold_strategy = :random`, default)
   so held-out locations lie inside the spatial support of each training fold
   (extrapolating splines across held-out contiguous blocks re-introduces
   confounding bias), while spatial dependence in the influence function is
   accounted for by the Conley (1999,
   [doi:10.1016/S0304-4076(98)00084-0](https://doi.org/10.1016/S0304-4076(98)00084-0))
   spatial HAC variance estimator ([`spatial_hac_variance`](@ref)). Contiguous
   [`spatial_block_folds`](@ref) (Roberts et al., 2017,
   [doi:10.1111/ecog.02881](https://doi.org/10.1111/ecog.02881)) are also
   provided for out-of-region predictive validation (`fold_strategy = :spatial_block`).

## Worked example

```@example spatial
using CausalTargeted, DataFrames, StableRNGs

df, truth = simulate_spatial_confounding(250; β = 1.5, rng = StableRNG(2026))

# Naive OLS ignoring space is severely biased by the smooth confounder U(s)
X_naive = hcat(ones(nrow(df)), df.A, df.W)
β_naive = (X_naive \ df.Y)[2]

# Cross-fitted Spatial+ with Conley spatial HAC variance
res = run_spatial_plus(
    df, :A, :Y, [:s1, :s2];
    baseline = [:W],
    folds = 5,
    rng = StableRNG(2026),
)

(;
    truth = truth.β,
    naive_ols = round(β_naive; digits = 3),
    spatial_plus = round(res.estimate; digits = 3),
    se_hac = round(res.se; digits = 3),
    se_iid = round(res.se_iid; digits = 3),
    overlap = res.diagnostics.spatial_overlap_status,
    r2_space = round(res.diagnostics.r2_exposure_space; digits = 3),
    morans_i_A = round(res.diagnostics.morans_i_exposure; digits = 3),
    morans_i_A_resid = round(res.diagnostics.morans_i_exposure_resid; digits = 3),
)
```

## Map spatial confounding on a real sampling network

### Locate the sites

The map uses 84 station locations in Oregon and Washington from NOAA's
[GHCN-Daily station inventory](https://www.ncei.noaa.gov/pub/data/ghcn/daily/ghcnd-stations.txt).
The bundled subset retains U.S. Historical Climatology Network stations
(`HCN`) in those two states from the 2 December 2026 update of version 3.35.
State outlines come from the U.S. Census Bureau's
[2024 cartographic boundary files](https://www.census.gov/geographies/mapping-files/2024/geo/carto-boundary-file.html)
at 1:20 million. Each map point marks an actual station. Exposure and outcome
values below are generated for the tutorial. See [Menne et al. (2012)](https://doi.org/10.1175/JTECH-D-11-00103.1)
for the station database.

To run the example in Julia, place the [station CSV](assets/spatial/pnw-stations.csv)
and [boundary CSV](assets/spatial/pnw-boundaries.csv) under `assets/spatial/`
in your working directory. Both contain longitude and latitude in decimal degrees.

```@example spatial-map
using CausalTargeted, CSV, DataFrames, Random, StableRNGs

sites = CSV.read("assets/spatial/pnw-stations.csv", DataFrame)
boundaries = CSV.read("assets/spatial/pnw-boundaries.csv", DataFrame)
@assert nrow(sites) == 84 == length(unique(sites.station_id))
(stations = nrow(sites), states = sort(unique(sites.state)))
```

### Give the exposure and outcome a common spatial cause

Assign a smooth surface ``U(s)`` to the station coordinates. Give both the
exposure and outcome a dependence on this surface, and leave some exposure
variation at nearby sites. The outcome equation sets the change in ``Y`` to
1.5 units per one-unit intervention on ``A`` at the same site.

```@example spatial-map
rng = StableRNG(2026)
n = nrow(sites)
U = (sites.lon .+ 120) ./ 4 .+ 0.25 .* sinpi.((sites.lat .- 45) ./ 3)
μ_A = 1.5 .* U
sites.A = μ_A .+ 0.7 .* randn(rng, n)
β = 1.5
sites.Y = β .* sites.A .+ 2 .* U .+ 0.5 .* randn(rng, n)
nothing # hide
```

### Compare the exposure maps

The two panels use the same exposure scale. The left shows the simulated
exposure. The right subtracts its known spatial mean ``\mu_A(s)`` so you can
see the variation that remains. In an observational study the spatial mean
must be estimated. The coordinates below use a local equirectangular display
centred on 120° W, 45° N. The estimator in the next step uses the original
longitude and latitude.

```@example spatial-map
using CairoMakie

east(lon) = 111.2 * cosd(45) * (lon + 120)
north(lat) = 111.2 * (lat - 45)
local_exposure = sites.A .- μ_A
limit = ceil(maximum(abs, vcat(sites.A, local_exposure)))
fig = Figure(size = (860, 475), fontsize = 15)
for (column, title, values) in (
    (1, "Simulated exposure", sites.A),
    (2, "Exposure minus its known spatial mean", local_exposure),
)
    ax = Axis(fig[1, column]; title, aspect = DataAspect(),
        xlabel = "East of 120° W (km)", ylabel = column == 1 ? "North of 45° N (km)" : "",
        xgridvisible = false, ygridvisible = false, xticks = [-300, 0, 300],
        yticks = [-300, 0, 300])
    hidespines!(ax, :t, :r)
    column == 2 && hideydecorations!(ax)
    for ring in groupby(boundaries, [:state, :ring])
        lines!(ax, east.(ring.lon), north.(ring.lat); color = :grey65, linewidth = 1)
    end
    scatter!(ax, east.(sites.lon), north.(sites.lat); color = values,
        colormap = :balance, colorrange = (-limit, limit), markersize = 9,
        strokecolor = :grey35, strokewidth = 0.45)
    xlims!(ax, -440, 330)
    ylims!(ax, -370, 500)
end
Colorbar(fig[2, 1:2]; limits = (-limit, limit), colormap = :balance,
    label = "Exposure units", vertical = false, width = Relative(0.55))
fig
```

### Fit Spatial+ using longitude and latitude

Estimate the effect without passing ``U`` or the known exposure mean. With
`metric = :haversine`, supply columns in longitude, latitude order and set the
Conley bandwidth in kilometres. The arbitrary 100 km bandwidth is held the
same throughout this example.

```@example spatial-map
naive = (hcat(ones(n), sites.A) \ sites.Y)[2]
fit = run_spatial_plus(sites, :A, :Y, [:lon, :lat];
    metric = :haversine, hac_bandwidth = 100, rng = StableRNG(7))
@assert all(isfinite, (naive, fit.estimate, fit.se))
(truth = β, naive = round(naive; digits = 2),
    spatial_plus = round(fit.estimate; digits = 2), hac_se = round(fit.se; digits = 2),
    overlap = fit.diagnostics.spatial_overlap_status)
```

Compare the two slopes with the known value of 1.5. The naive regression mixes
the intervention effect with the spatial association induced by ``U``. The
Spatial+ fit uses the exposure variation that remains after estimating spatial
smooths in the training folds. The result illustrates one synthetic realisation
on this station network. For the identifying assumptions and diagnostic limits,
see [Identification assumptions and failure modes](#Identification-assumptions-and-failure-modes).

## Projected vs. GPS `(lon, lat)` GIS coordinates

- **Projected GIS coordinates** (UTM, British National Grid / OSGB36, or local
  grid metres/km): use the default `metric = :euclidean`; `hac_bandwidth` and
  `morans_i` bandwidths are in your coordinate units.
- **Unprojected GPS / WGS84 coordinates** (`coords = [:lon, :lat]` in decimal
  degrees): pass `metric = :haversine`. Distances and bandwidths are computed
  in **kilometres** via great-circle Haversine distance, and the thin-plate
  spline basis projects coordinates onto a local tangent plane in kilometres
  before standardisation—avoiding latitude distortion with zero extra GIS
  dependencies.

## Composing spatial primitives with LMTP

The building blocks—[`spatial_basis`](@ref), [`transform_spatial_basis`](@ref),
[`spatial_block_folds`](@ref), [`spatial_hac_variance`](@ref), and
[`morans_i`](@ref)—also work standalone, so you can attach spatial basis columns
to a `DataFrame` for `run_lmtp_grid` / `run_discrete_lmtp` and compute Conley
HAC standard errors on any EIF vector.

See the [Discrete, hurdle, MSM, DiD & spatial API](api/discrete_msm.md#Spatial-confounding)
for full docstrings.
