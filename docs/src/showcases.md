# Case Studies

```@meta
CurrentModule = CausalTargeted
```

Each case study in the CDCS showcase suite follows a three-stage workflow: verify floating-point parity against an independent reference implementation on public data, record transparent warmed benchmarks on aligned in-memory inputs, and make the underlying causal, inferential, or dynamical assumptions explicit. Standalone reproduction scripts, manuscript sources, and data-acquisition instructions live in `scripts/showcases/` in the [CDCS repository](https://github.com/SimonAB/causal-dynamics-book/tree/main/scripts/showcases).

### Benchmark protocol

Reported timings compare the reference implementation and Julia on the **same machine** (arm64), with inputs already in memory and after short warm-up runs that exclude language startup and compilation. Where a serial reference is the natural baseline (R, or a single-threaded C++ library), Julia is first timed with ``--threads=1`` so the comparison is like-for-like on one core. When a kernel parallelises cleanly, a second Julia pass with ``--threads=auto`` shows what the same code can do once the machine’s cores are available; that multi-thread figure is an upper bound for this host, not a claim about every deployment. Absolute milliseconds will vary across hardware; the parity checks and the single-thread ratios are the portable part of the record.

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

Following the protocol above, both languages run in memory on the same arm64 host (R 4.6.1 vs Julia 1.13.4). The table separates ``--threads=1`` (like-for-like against serial R) from ``--threads=auto`` (here, 20 threads) for the wild cluster bootstrap, which is where multi-threading earns its keep:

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

## NHEFS smoking cessation and weight (Hernán & Robins)

*Primary source:* Hernán, M. A., & Robins, J. M. (2020). *Causal Inference: What If*. Chapman & Hall/CRC. Public extract: [`causaldata::nhefs`](https://vincentarelbundock.github.io/Rdatasets/doc/causaldata/nhefs.html).

Complete-case analysis of quitting smoking (`qsmk`) on 11-year weight change (`wt82_71`) with the confounders of the book (`sex`, `race`, `age`, `education`, `smokeintensity`, `smokeyrs`, `exercise`, `active` and baseline weight `wt71`, with quadratic terms and, in the g-formula, a `qsmk × smokeintensity` interaction; `N = 1{,}566`).

| Estimator | R 4.6.1 | Julia 1.13.4 | Max ``|\text{R} - \text{Julia}|`` |
|:--|--:|--:|--:|
| Naive mean contrast | +2.541 kg | +2.541 kg | `2.22e-15` |
| Stabilised IPW | +3.441 kg | +3.441 kg | `8.29e-13` |
| Linear g-formula | +3.517 kg | +3.517 kg | `4.44e-16` |
| CausalTargeted one-step g-comp | — | +3.417 kg (SE `0.528`) | — |

Warmed IPW / g-formula kernels (31 runs on the same arm64 host; Julia ``--threads=1`` against serial R): medians `6.0` / `4.0` ms in R versus `0.54` / `0.38` ms in Julia (~11× / ~10×). These complete-case kernels are small, so absolute times are modest; the single-thread ratios still place the Julia arithmetic on an equal footing with R. An annual `DiscreteTimeCDM` in the companion CDCS scripts contrasts sustained abstinence versus a one-year quit pulse under assumed drifts. Its year-11 contrast of `+3.50` kg is the drift difference put into the model, chosen near the IPW estimate; it illustrates how schedules are stated and is not a further estimate or forecast. Scripts: [`scripts/showcases/nhefs`](https://github.com/SimonAB/causal-dynamics-book/tree/main/scripts/showcases/nhefs).

## California Proposition 99 (Abadie, Diamond & Hainmueller, 2010)

*Primary paper:* Abadie, A., Diamond, A., & Hainmueller, J. (2010). *JASA*, 105(490), 493–505. [doi:10.1198/jasa.2009.ap08746](https://doi.org/10.1198/jasa.2009.ap08746). Panel: [`synthdid` `california_prop99.csv`](https://raw.githubusercontent.com/synth-inference/synthdid/master/data/california_prop99.csv).

| Estimator | R | Julia (`run_did_2x2` / matching SC) | Max ``|\text{R} - \text{Julia}|`` |
|:--|--:|--:|--:|
| 2×2 DiD ATT (1988 vs 2000) | −26.811 packs | −26.811 packs | `1.42e-14` |
| Synthetic-control post mean gap (1989–2000) | −18.997 packs | −18.997 packs | `6.62e-10` (weights `7.39e-12`) |

No standard error is reported for the DiD contrast: with one treated state, variation between treated units cannot be estimated. Pre-treatment MSPE on packs-per-capita (1970–1988) was `2.91`. Warmed synthetic-control fits on the same arm64 host (11 runs; Julia ``--threads=1`` against serial R): R median `481` ms versus Julia `31.4` ms (~15×). The 2×2 DiD panel is tiny enough that R’s wall-clock timer sits on its floor; we therefore treat DiD as a parity check and report speed for the synthetic-control programme, which is the heavier shared kernel. The synthetic control here is a packs-only projected-gradient fit on the donor pool (no Abadie–Diamond–Hainmueller covariates); the ``≈ −19`` pack post-period gap is in the published ballpark, not a line-for-line `Synth` replication. Scripts: [`scripts/showcases/prop99`](https://github.com/SimonAB/causal-dynamics-book/tree/main/scripts/showcases/prop99).

![DiD SWIG visual grammar for the two-period never-treated contrast](assets/showcases/prop99_did_swig.svg)

## LaLonde NSW and JOBS II

Committed fixtures under [`docs/data/`](https://github.com/SimonAB/CausalTargeted.jl/tree/main/docs/data) are now mirrored as standalone CDCS showcases:

- **LaLonde NSW** ([`scripts/showcases/lalonde`](https://github.com/SimonAB/causal-dynamics-book/tree/main/scripts/showcases/lalonde)): the randomised comparison (445 men) gives $1,794 unadjusted and $1,755 (SE 749) by one-step g-computation. An observational comparison with the same treated men and survey comparison units (`MatchIt::lalonde`, 614 rows) gives −$635 unadjusted and $1,019 by plug-in g-computation, the value held as the stress freeze.
- **JOBS II mediation** ([`scripts/showcases/jobs_ii`](https://github.com/SimonAB/causal-dynamics-book/tree/main/scripts/showcases/jobs_ii)): `CausalMediation.run_mediation_grid` for `treat → job_seek → depress2` on the first 400 rows of `mediation_jobs.csv`. The present grid reports weak overlap / unsupported-policy status under the default shift encoding; treat it as a fixture elevation and API smoke path, not a polished natural-effects claim.
