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
