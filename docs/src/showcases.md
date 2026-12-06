# Case Studies

```@meta
CurrentModule = CausalTargeted
```

Each case study in the CDCS showcase suite follows a three-stage workflow: verify floating-point parity against an independent reference implementation on public data, record transparent warmed benchmarks on aligned in-memory inputs, and make the underlying causal, inferential, or dynamical assumptions explicit. Standalone reproduction scripts, manuscript sources, and data-acquisition instructions live in `scripts/showcases/` in the [CDCS repository](https://github.com/SimonAB/causal-dynamics-book/tree/main/scripts/showcases).

## School-based deworming and transmission dynamics (Miguel & Kremer, 2004)

This case study reproduces the Table IX school-participation regressions of Miguel and Kremer's Primary School Deworming Project (PSDP) in western Kenya (Miguel & Kremer, 2004, *Econometrica*, [doi:10.1111/j.1468-0262.2004.00481.x](https://doi.org/10.1111/j.1468-0262.2004.00481.x)), audits the 2004 coding discrepancy documented by Aiken et al. (2015, *International Journal of Epidemiology*, [doi:10.1093/ije/dyv127](https://doi.org/10.1093/ije/dyv127)) against the updated 2014 Harvard Dataverse v2.1 archive ([doi:10.7910/DVN/28038](https://doi.org/10.7910/DVN/28038)), and embeds the trial's baseline parameterisation in a discrete-time causal dynamical model (`CausalDynamics.jl`).

### Numerical parity and 2004 vs 2014 audit

On the updated 2014 pupil-year sample (``N = 56{,}496`` across 75 school clusters), an independent R reference (`reference.R`, cross-checked against `lm()` and `sandwich::vcovCL(..., type = "HC1", cadjust = TRUE)` to ``< 10^{-13}``) exports the aligned design matrix and a deterministic ``75 \times 999`` Rademacher draw matrix (seed `2026`) so R 4.6.1 and Julia 1.13.4 operate on identical inputs.

| Specification / Effect | Estimate (pp) | Cluster SE (pp) | ``t``-statistic | Notes |
|:--|:--|--:|--:|:--|
| Table IX Col 1 (`t_any`) | +5.73 | 1.40 | 4.11 | ``N = 56{,}496``, 75 clusters, 25 params |
| Table IX Col 2 (`t1`) | +6.34 | 1.48 | 4.28 | ``N = 56{,}496``, 75 clusters, 26 params |
| Table IX Col 2 (`t2`) | +3.86 | 2.06 | 1.87 | ``N = 56{,}496``, 75 clusters, 26 params |
| Table IX Col 3 (`t1`) | +6.23 | 1.38 | 4.50 | WCB SE `1.35` pp, 95% ``[3.64, 8.78]`` pp |
| Table IX Col 3 (`t2`) | +3.34 | 2.13 | 1.57 | WCB SE `2.15` pp, 95% ``[-0.82, 7.39]`` pp |
| Table IX Col 3 (`avg_spillover`) | -1.68 | 3.00 | -0.56 | Evaluated at weighted means `605.3` / `1,632.1` |
| Table IX Col 3 (`total_effect`) | +3.84 | 3.21 | 1.20 | Direct + average externality |

In the original 2004 scripts (``N = 56{,}487``), `pop_36k_original` was initialised to `pop1_3km_original` in Year 1 rather than `pop1_36k_original`. Correcting that initialisation leaves direct first- and second-year attendance estimates nearly unchanged while reversing the reduced-form average spillover and halving the composite total effect:

| Term (Table IX Col 3) | Original 2004 (pp, SE) | Updated 2014 (pp, SE) | Shift (pp) |
|:--|:--|--:|--:|
| First-year treatment (`t1`) | +6.02 (1.49) | +6.23 (1.38) | +0.21 |
| Second-year treatment (`t2`) | +3.37 (2.09) | +3.34 (2.13) | -0.03 |
| Average spillover | +2.00 (1.35) | -1.68 (3.00) | -3.68 |
| Total effect | +7.46 (2.73) | +3.84 (3.21) | -3.62 |

![Table IX R 4.6.1 and Julia 1.13.4 point-estimate parity and 999-draw wild cluster bootstrap distributions](assets/showcases/miguel_kremer_parity_wcb.png)

### Warmed arm64 benchmarks

Both languages are benchmarked in memory on arm64 (R 4.6.1 vs Julia 1.13.4), separating `--threads=1` (fair single-core baseline against serial R) from `--threads=auto` (20-thread multi-core ceiling for the wild cluster bootstrap):

| Kernel / Implementation | Max ``|\text{R} - \text{Julia}|`` | Median (ms) | IQR (ms) | Speedup vs R |
|:--|:--|--:|--:|--:|
| Kernel A: WLS + HC1 VCV (31 runs), R 4.6.1 | — | 61.00 | 60.77–63.97 | 1.00× |
| Kernel A: WLS + HC1 VCV (31 runs), Julia (1 thread) | `1.45e-13` (coef), `5.78e-14` (SE) | 24.06 | 23.60–24.76 | **2.53×** |
| Kernel B: Wild Cluster Bootstrap (``B = 999``, 11 runs), R 4.6.1 | — | 3,066.95 | 3,064.97–3,078.11 | 1.00× |
| Kernel B: Wild Cluster Bootstrap (``B = 999``, 11 runs), Julia (1 thread) | `1.27e-14` (SE), `3.24e-13` (q025/q975) | 128.60 | 126.86–132.74 | **23.85×** |
| Kernel B: Wild Cluster Bootstrap (``B = 999``, 11 runs), Julia (20 threads) | `1.27e-14` (SE), `3.24e-13` (q025/q975) | 103.75 | 93.81–107.83 | **29.56×** (1.24× vs 1t) |

![Original 2004 versus updated 2014 Table IX Column 3 estimates and warmed arm64 runtimes on log scale](assets/showcases/miguel_kremer_benchmark.png)

### Five-year dynamical counterfactuals

Calibrating a semi-annual (6-month step, ``\text{horizon} = 10`` = 5 years) `DiscreteTimeCDM` in `CausalDynamics.jl` to PSDP Table VII baselines (`52.0%` moderate-to-heavy helminth prevalence in Group 2, `26.97%` in Group 1 after 1 year of treatment, `75.0%` school participation) and simulating `2,000` paired shared-``U`` trajectories (seed `2026`) contrasts five treatment regimes:

| Paired contrast | Horizon | ``\Delta`` Reservoir (pp) | ``\Delta`` Prevalence (pp ± SE) | ``\Delta`` Participation (pp ± SE) |
|:--|:--|--:|--:|--:|
| `single_pulse` vs `endemic` | Year 1 (``t = 2``) | -9.74 | -10.15 ± 0.006 | +3.65 ± 0.002 |
| `single_pulse` vs `endemic` | Year 5 (``t = 10``) | -0.30 | -0.32 ± 0.000 | +0.13 ± 0.000 |
| `bounce_back` (`single_pulse` Y5 − Y1) | Year 5 vs Year 1 | +9.49 | +9.66 ± 0.132 | -3.37 ± 0.090 |
| `local_only_annual` vs `endemic` | Year 5 (``t = 10``) | -2.59 | -7.41 ± 0.011 | +3.06 ± 0.004 |
| `stepped_wedge_spillover` vs `endemic` | Year 2 (``t = 4``) | -16.34 | -9.45 ± 0.007 | +3.00 ± 0.002 |
| `stepped_wedge_spillover` vs `endemic` | Year 5 (``t = 10``) | -33.81 | -38.72 ± 0.023 | +13.50 ± 0.008 |
| `coordinated_biannual` vs `endemic` | Year 5 (``t = 10``) | -34.71 | -39.42 ± 0.023 | +13.78 ± 0.008 |
| `spillover_attenuation` (`coordinated` − `local_annual`) | Year 5 (``t = 10``) | -32.12 | -32.01 ± 0.020 | +10.72 ± 0.006 |

Static two-year contrasts miss post-pulse reinfection bounce-back (`+9.66` pp prevalence between Year 1 and Year 5), pre-treatment spillover gains in stepped-wedge comparisons (`-9.45` pp by Year 2 before local treatment), and the coordination penalty (`-32.01` pp prevalence and `+10.72` pp participation between coordinated biannual and isolated annual local treatment at Year 5).
