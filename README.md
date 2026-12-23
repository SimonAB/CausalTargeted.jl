# CausalTargeted.jl

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21703329.svg)](https://doi.org/10.5281/zenodo.21703329)
[![Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://simonab.github.io/CausalTargeted.jl/dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Part of the [Causal Dynamics of Complex Systems (CDCS)](https://simonab.github.io/cdcs/) Julia package ecosystem. An early draft of [*Causal Dynamics of Complex Systems*](https://simonab.github.io/causal-dynamics-book/) uses the packages as a pedagogical implementation.

CausalTargeted brings together established methods and recent advances in causal estimation. The estimators are implemented directly in Julia from their published mathematical specifications. See [Related literature and software](#related-literature-and-software) for the original papers and companion implementations.

CausalTargeted implements cross-fitted targeted estimators for continuous and
longitudinal exposures: longitudinal modified treatment policies (LMTP),
point-treatment repeated-outcome profiles with joint covariance, positivity
diagnostics, nested Monte Carlo stability checks, omitted-confounder
sensitivity, and parametric regression standardisation. Interventional
mediation (TE / NDE / NIE under MTP) is provided by the companion
CausalMediation package.
Defaults favour small-to-moderate sample sizes. Identification is delegated to
[CausalDynamics.jl](https://github.com/SimonAB/CausalDynamics.jl).

For intermittently observed outcomes, the [longitudinal prediction-powered
inference tutorial](docs/src/ppi.md) uses external scores to improve precision
under sequential MAR. It covers both VA-PPI reference groups and an experimental
doubly robust extension for linear models.

**Design principles:** [DESIGN.md](DESIGN.md) · [NAMING.md](NAMING.md) ·
[BOUNDARIES.md](BOUNDARIES.md) · [ecosystem](https://github.com/SimonAB/causal-dynamics-book/blob/main/packages/DESIGN_PRINCIPLES.md)

> On the Julia **General** registry (`Pkg.add("CausalTargeted")`). The current development version requires Julia **1.13+**.
> Hard dependency [CausalDynamics.jl](https://github.com/SimonAB/CausalDynamics.jl);
> optional [CausalMediation.jl](https://github.com/SimonAB/CausalMediation.jl) for mediation façades.
> Registry tracking: [REGISTRATION.md](REGISTRATION.md).

## Installation

```julia
using Pkg
Pkg.add("CausalTargeted")
using CausalTargeted
```

Version **0.5.0** is registered in General (with **0.5.3** prepared on the `main`
tip, pending General registration). It adds one-level hierarchical Bayesian
Gaussian, logistic, count (`:poisson`, `:nb2`), and two-part hurdle models,
optional `CausalTargetedPSISExt` (`correction = :psis`), and `endpoint_mc_bounds`.
See [CHANGELOG.md](CHANGELOG.md) for changes and
[REGISTRATION.md](REGISTRATION.md) for the registered source and release tag.

Development tip of `main`:

```julia
Pkg.add([
    PackageSpec(url="https://github.com/SimonAB/CausalDynamics.jl.git"),
    PackageSpec(url="https://github.com/SimonAB/CausalTargeted.jl.git"),
])
```

From a local clone:

```julia
Pkg.develop([
    PackageSpec(path="path/to/CausalDynamics.jl"),
    PackageSpec(path="path/to/CausalTargeted.jl"),
])
```

The registered release resolves CausalDynamics 0.5 from General. Compatible
development checkouts may also be used.

## Quick start

```julia
using CausalTargeted, CausalDynamics

df, _ = simulate_linear_mtp(200)
opts = recommend_run_options(size(df, 1); engine = :lmtp)
grid = run_lmtp_grid(
    df, :A, :Y;
    baseline = [:W],
    deltas = [-0.5, 0.0, 0.5],
    folds = opts.folds,
    learners_outcome = opts.learners_outcome,
    learners_trt = opts.learners_trt,
    parallel = opts.parallel,
    positivity = opts.positivity,
)
```

Repeated outcomes under a static binary treatment (joint $\Sigma$ for profile contrasts):

```julia
df, truth = simulate_repeated_outcome_ate(500)
res = run_repeated_outcome_msm(
    df, :A, [:Y1, :Y2, :Y3, :Y4];
    baseline = [:W], folds = 3, learners = (:glm, :mean),
)
# τ̂(t₃) − τ̂(t₂) with SE from the joint covariance
c = msm_contrast(res, 3, 2)
```

Fit an outcome model once and standardise predictions over a target population
under two treatment values:

```julia
using CausalTargeted, DataFrames, StatsModels

training = DataFrame(Y=[1.0, 2.0, 2.5, 3.5, 1.3, 2.2],
                     A=[0, 1, 0, 1, 0, 1], X=[0.0, 0.0, 1.0, 1.0, 2.0, 2.0])
fit = fit_parametric_gcomp(@formula(Y ~ A + X), training; family=:gaussian)
target = select(training, Not(:Y))
effect = gcomp_contrast(fit, target; treatment=:A, reference=0, comparison=1)
```

This fitted parametric workflow is distinct from the cross-fitted `run_gcomp`
and LMTP estimators. It also supports selected GLM families and, through an
optional extension, supported mixed models; see the [methods guide](https://simonab.github.io/CausalTargeted.jl/dev/methods/).

## Ecosystem

An optional GraphPPL/RxInfer extension now provides Bayesian logistic regression
and approximate fixed-cohort risk contrasts, retaining raw and linear-response
covariance separately. See the [logistic guide](docs/src/bayesian_logistic.md)
for convergence checks, uncertainty gates and approximation assumptions.

CausalTargeted also provides exact conjugate Gaussian Bayesian
g-computation, fixed-cohort policy contrasts with joint Student-t uncertainty,
and a posterior-mean Gaussian Super Learner candidate. Priors are explicit;
credible intervals and existing EIF inference have separate contracts. See the
[Bayesian guide](docs/src/bayesian.md) and [validation report](docs/BAYESIAN_VALIDATION.md).

CausalDynamics supplies graphs and identification certificates. CausalTargeted
fits nuisance models and estimates LMTP, repeated-outcome MSM, DiD and related
contrasts. [CausalMediation.jl](https://github.com/SimonAB/CausalMediation.jl)
provides mediation; [DAGMakie.jl](https://github.com/SimonAB/DAGMakie.jl)
provides causal graph figures and the base browser studio (`dag_studio`);
[CausalWorkbench.jl](https://github.com/SimonAB/CausalWorkbench.jl) extends
`dag_studio(state, df)` with interactive data falsification and
certificate-gated LMTP estimation (`estimate_from_workbench`,
`screen_feasible_additive_shifts`). Point-treatment CM/ATE/AIE workflows remain
complementary to [TMLE.jl](https://github.com/TARGENE/TMLE.jl).

Finite weight caps, clamped continuous policies and other unsupported score
contracts return point estimates with unavailable inferential SEs and limits.
Check `inference_status` and the [methods guide](https://simonab.github.io/CausalTargeted.jl/dev/methods/)
before interpreting intervals. Uncapped supported EIF routes still require
overlap, suitable nuisance fits and moment assumptions; small-sample nominal
coverage is not established by the regression tests.

The [ecosystem comparison](https://github.com/SimonAB/causal-dynamics-book/blob/main/packages/ECOSYSTEM_COMPARISON.md)
describes the boundaries between these packages and related R/Python tools.

## Testing and validation

CI runs the full suite on Julia **1.13** on Linux and macOS, resolving
CausalDynamics and CausalMediation from General. Focused logistic checks cover
Julia **1.13** with RxInfer **6**. Default `Pkg.test` keeps API and
invalid-input coverage; set `UNIT_STRESS=1` (alias `CT_UNIT_STRESS=1`) for
multi-seed recovery, MixedModels/NB2 trajectory recovery, and the estimand ×
`handle_missing` strategy matrix. Quarto stress notebooks extend coverage to
real and semi-synthetic cohorts (see [STRESS.md](STRESS.md)).

| Guardrail | What we exercise | Where |
|-----------|------------------|-------|
| **Unit / API** | Covariate schema, missing-data policies (`:drop`, IPCW, imputation), Super Learner / metalearners, LMTP and discrete LMTP grids, repeated-outcome MSM, sequential / survival policies, g-comp, DiD, sensitivity, transport, certificates, MTP plotting | `test/` |
| **Synthetic recovery** | Oracle TE / NDE / NIE under known DGPs; lean smoke in default CI; multi-seed / $n_\mathrm{mc}$ / learner grids under `UNIT_STRESS=1` | `test/test_recovery.jl`, `test/test_core.jl`, `test/test_metalearners.jl` |
| **Missingness matrix** | Edge-case policies always; full estimand × handle\_missing grid under `UNIT_STRESS=1` | `test/test_missingness_edge_cases.jl`, `test/test_missing_strategies_matrix.jl`, `test/test_posterior_imputation.jl` |
| **Integration / extensions** | CausalMediation weakdep façades, MLJ / EvoTrees / XGBoost / Flux learners, Makie MTP curves; MixedModels trajectory recovery under `UNIT_STRESS=1` | `test/test_mediation.jl`, `test/test_mlj_ext.jl`, `test/test_mtp_plotting.jl`, `test/test_mixedmodels.jl` |
| **Stress (pre-ship)** | Structural → Dynamical → Observable path; smoke-freeze matrices; timings and signed errors | [docs/stress/stress_validation.qmd](docs/stress/stress_validation.qmd) |
| **Deep SCM estimation** | Mediation / LMTP on encoded codes; missing $Y$ under certificates | [docs/stress/deep_scm_estimation_stress.qmd](docs/stress/deep_scm_estimation_stress.qmd) |
| **Missingness stress** | Structural certificates × Observable strategies × posterior pooling | [docs/stress/missingness_grid_stress.qmd](docs/stress/missingness_grid_stress.qmd), [missingness_posterior_stress.qmd](docs/stress/missingness_posterior_stress.qmd) |
| **Real / benchmark data** | CircVax sheep, tiny ecology tables, IHDP NPCI, LaLonde, airquality (incl. missing), JOBS II mediation | [docs/stress/stress_validation.qmd](docs/stress/stress_validation.qmd) · fixtures in [docs/data/](docs/data/) |
| **Harness** | Edge-unit smoke + optional Quarto render | [causal-dynamics-book/scripts/stress_harness](https://github.com/SimonAB/causal-dynamics-book/tree/main/scripts/stress_harness) |

If you have a scenario that should be harder to pass (tighter freeze bounds, heavier missingness, larger ecology or cohort LMTP), please open an issue — we welcome stress cases that expose gaps before users do.

## Reproducible case studies

An end-to-end case study in the companion CDCS repository verifies numerical parity against an R reference implementation, records warmed benchmarks, and contrasts static regression summaries with explicit causal and dynamical policy formulations. Full tables, figures, and citations appear on the [Case Studies](https://simonab.github.io/CausalTargeted.jl/dev/showcases/) page ([source](docs/src/showcases.md)).

| Study | Reference | Parity & benchmark | Causal / dynamical focus |
|-------|-----------|--------------------|--------------------------|
| **PSDP school deworming** | Miguel & Kremer (2004, *Econometrica*, [doi:10.1111/j.1468-0262.2004.00481.x](https://doi.org/10.1111/j.1468-0262.2004.00481.x)); Aiken et al. (2015, *IJE*, [doi:10.1093/ije/dyv127](https://doi.org/10.1093/ije/dyv127)) | Table IX WLS + HC1 (`N = 56,496`, 75 clusters) matches R 4.6.1 within `1.45e-13` (coef) / `5.78e-14` (SE); `B = 999` WCB runs `23.85×` faster on 1 thread (`128.60` vs `3,066.95` ms) and `29.56×` on 20 threads (`103.75` ms) | Audits the 2004 3–6 km bug (`+2.00` vs `−1.68` pp average spillover) and embeds parameters in a 5-year `CausalDynamics.jl` transmission model |
| **NHEFS cessation → weight** | Hernán & Robins (2020), *What If*; [`causaldata::nhefs`](https://vincentarelbundock.github.io/Rdatasets/doc/causaldata/nhefs.html) | Complete-case IPW / g-formula (`N = 1,566`) match R within `8.29e-13`; one-step g-comp ATE `+3.42` kg (SE `0.528`) | Annual cessation–weight `DiscreteTimeCDM` illustrating quit schedules under assumed drifts |
| **California Prop 99** | Abadie, Diamond & Hainmueller (2010, *JASA*, [doi:10.1198/jasa.2009.ap08746](https://doi.org/10.1198/jasa.2009.ap08746)) | 2×2 DiD ATT `−26.811` packs matches R within `1.42e-14`; SC post gap `−18.997` within `6.62e-10`; SC fit ~15× faster (`31.4` vs `481` ms) | `run_did_2x2` + matching synthetic control; DiD SWIG via DAGMakie |
| **LaLonde NSW / JOBS II** | LaLonde (1986); Imai, Keele & Yamamoto (2010) | LaLonde: experimental $1,755 (SE 749) beside observational $1,019; JOBS II: mediation grid on `mediation_jobs.csv` | Experimental benchmark for an observational adjustment; mediation API smoke path |

## Optional Super Learner candidates

Default grid library is lean (`:glm`, `:mean`). Use `RICH_SL_LEARNERS` when you
want interactions / elastic-net / Random Forest / EvoTrees; load the matching
weakdeps first:

```julia
using CausalTargeted
using CausalMediation       # mediation façades (TE / NDE / NIE grids)
using MLJ, MLJLinearModels  # :glmnet_* and :mlj_*
using MLJDecisionTreeInterface  # :randomforest (in RICH_SL_LEARNERS)
using EvoTrees              # :evotree, :evotree_deep

fit_super_learner(X, y; learners = (:glm, :mlj_ridge, :mlj_lasso, :mean))

using MLJXGBoostInterface   # :xgboost (opt-in only; not in RICH_SL_LEARNERS)
fit_super_learner(X, y; learners = (:glm, :randomforest, :xgboost, :mean))

using MLJFlux  # activates CausalTargetedMLJFluxExt (also needs MLJ)
fit_super_learner(X, y; learners = (:glm, :mlj_mlp, :mean))
```

Linear MLJ fits column-standardise features (leading intercept of ones is
dropped). Tree learners (`:randomforest`, `:xgboost`) drop the intercept only
and leave predictors unscaled. Neural learners and `:xgboost` are never included
in `SMALL_N_SL_LEARNERS` / `adaptive_learners`; `:randomforest` is in
`RICH_SL_LEARNERS` but not in the adaptive path.

Binary nuisances default to `metalearner=:nnloglik` (R `SuperLearner::method.NNloglik`).
The ensemble NNLS metalearner is `:nnls`; the discrete Super Learner is
`:cv_selector`. Nest an ensemble Super Learner inside that selector with
`nested_sl_candidate` (Phillips eSL-inside-dSL; opt-in). Categorical outcomes use
`family=:multinomial`; categorical treatments in LMTP use `run_discrete_lmtp` at a
single time (classification density ratios). Multi-time factor recodes use
`SequentialPolicy` `policies` (`DiscreteTreatmentPolicy` per time, or one policy
broadcast). `estimand_from_query` maps a discrete `InterventionalPolicyQuery` to
`DiscreteInterventionalMean`; sequential factor recodes need `policies` plus wide
`treatments`.

```julia
fit_super_learner(X, y;
    learners = (:logistic, :mean),
    family = :binomial,
    metalearner = :nnloglik,
)

inner = nested_sl_candidate((:glm, :mean); name = :esl, metalearner = :nnls)
fit_super_learner(X, y; learners = (:mean, inner), metalearner = :cv_selector)
```

## LMTP inference and weight caps

Finite default ratio caps leave point estimation available but gate ordinary EIF uncertainty (`NaN` SEs, limits,
and influence curves; `inference_status=:truncated_weights`). The uncertainty gate leaves a computed point result
unchanged, while targeting or nuisance-cache repairs may change fitted values across releases. Set
`weight_truncation=false` for supported discrete
finite-support policies or an unclamped constant additive Gaussian shift. This opts out of package-level caps;
numerical guards inside the selected learner remain active. The uncapped route does not promise nominal coverage
in small samples. The default hard-clamped continuous policy maps ranges of exposure values to boundary atoms, so it warns and reports `inference_status=:unsupported_clamped_policy` with unavailable EIF limits. For a distinct smooth, invertible bounded policy, set fixed scientific bounds and use:

```julia
policy = smooth_bounded_logit_shift_policy(0.0, 1.0)
grid = run_lmtp_grid(data, :A, :Y; baseline = [:W], policy,
    weight_truncation = false, density_ratio = :gaussian)
```

Here `δ` shifts `logit((A-L)/(U-L))`; observed exposures must lie strictly inside the prespecified bounds. Uncapped EIF intervals still rely on overlap, nuisance-model and moment conditions, and do not guarantee nominal small-sample coverage. See the [methods guide](https://simonab.github.io/CausalTargeted.jl/dev/methods/) and [Díaz et al. (2023)](https://doi.org/10.1080/01621459.2021.1955691).

## MTP effect curves (optional Makie)

After `run_lmtp_grid` or `run_mediation_grid`, visualise δ-indexed estimates with
`plot_mtp_curve` (load `CairoMakie` to activate the extension):

```julia
using CausalTargeted, CairoMakie

grid = run_lmtp_grid(data, :A, :Y; baseline = [:W])
fig, ax = plot_mtp_curve(grid; title = "Exposure → outcome")
```

Mediation grids pass TE / NDE / NIE on the same axes; optional clamp strips use
the `clamp` column when present.

## Related packages

This package covers **continuous and categorical-treatment LMTP** (including
sequential factor recodes), repeated-outcome MSMs, and parametric/Bayesian
g-computation. Interventional mediation (TE / NDE / NIE under MTP) lives in
[CausalMediation.jl](https://github.com/SimonAB/CausalMediation.jl); for
point-treatment CM / ATE / AIE, prefer
[TMLE.jl](https://github.com/TARGENE/TMLE.jl). Graphs and identification live
upstream in CausalDynamics (`prepare_for_tmle` bridges to TMLE.jl).

| Package | Role |
|---------|------|
| [TMLE.jl](https://github.com/TARGENE/TMLE.jl) | Point-treatment CM / ATE / AIE (TMLE, OSE, C-TMLE) |
| [CausalDynamics.jl](https://github.com/SimonAB/CausalDynamics.jl) | Graphs and identification certificates (required upstream) |
| [DAGMakie.jl](https://github.com/SimonAB/DAGMakie.jl) | DAG figures and interactive browser DAG Studio (`dag_studio`) |
| [CausalWorkbench.jl](https://github.com/SimonAB/CausalWorkbench.jl) | Interactive browser workbench extending `dag_studio(state, df)` with data falsification and certificate-gated LMTP estimation |
| [CausalTables.jl](https://github.com/salbalkus/CausalTables.jl) | SCM-aware tables; often paired with TMLE.jl |
| [CausalInference.jl](https://github.com/mschauer/CausalInference.jl) | Structure learning and classical graphical criteria |

R analogues for the continuous / mediation slice (`lmtp`, `crumble`,
`SuperLearner`, `tmle`) are conceptual parity, not API identity; see
[NAMING.md](NAMING.md).

## Documentation

- [Documenter site](https://simonab.github.io/CausalTargeted.jl/dev/) (getting started, methods, small-*n* checklist, live figures)
- [Getting started](https://simonab.github.io/CausalTargeted.jl/dev/getting-started/) — identify → estimate walk-throughs
- [Methods and literature](docs/src/methods.md) — maps APIs to papers
- [Stress validation](STRESS.md) — Quarto notebook with dataset analyses, expected vs actual, DAGMakie / MTP figures ([`docs/stress/stress_validation.qmd`](docs/stress/stress_validation.qmd); [Documenter summary](https://simonab.github.io/CausalTargeted.jl/dev/stress_validation/); harness in [causal-dynamics-book](https://github.com/SimonAB/causal-dynamics-book/tree/main/scripts/stress_harness))
- [References](docs/src/references.md) — DOIs and BibTeX keys shared with the CDCS book
- [CDCS book](https://simonab.github.io/causal-dynamics-book/) — worked identify → estimate → display examples

Build Documenter pages locally:

```bash
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/make.jl
```

## Acknowledgements

Developed in the [CDCS Julia package set](https://github.com/SimonAB/causal-dynamics-book/tree/main/packages).
Maintainer: [Simon A. Babayan](https://orcid.org/0000-0002-4949-1117).

The LMTP and mediation estimators follow the identification and efficient-influence
theory of Díaz, Williams, Hoffman, Schenck, Hejazi, Rudolph, Liu, and
collaborators, and the targeted-learning / Super Learner programme of van der
Laan, Polley, Hubbard, Rose, and co-authors. Closest R companions are
[`lmtp`](https://cran.r-project.org/package=lmtp) (Williams & Díaz, 2023),
[`crumble`](https://cran.r-project.org/package=crumble) (Liu et al., 2025),
[`medoutcon`](https://cran.r-project.org/package=medoutcon),
[`SuperLearner`](https://cran.r-project.org/package=SuperLearner), and
[`tmle`](https://cran.r-project.org/package=tmle). Point-treatment CM / ATE / AIE
remain in [TMLE.jl](https://github.com/TARGENE/TMLE.jl).

## Related literature and software

This package provides Julia-native implementations of the following papers
(full list in [docs/src/references.md](docs/src/references.md)):

- Díaz Muñoz & van der Laan (2012). Population intervention causal effects based on stochastic interventions. *Biometrics*. [doi:10.1111/j.1541-0420.2011.01685.x](https://doi.org/10.1111/j.1541-0420.2011.01685.x) — `ShiftPolicy`
- Díaz, Williams, Hoffman & Schenck (2023). Nonparametric causal effects based on longitudinal modified treatment policies. *JASA*. [doi:10.1080/01621459.2021.1955691](https://doi.org/10.1080/01621459.2021.1955691) — `run_lmtp_grid`, sequential LMTP
- Díaz, Hoffman & Hejazi (2024). Causal survival analysis under competing risks using LMTPs. *Lifetime Data Analysis*. [doi:10.1007/s10985-023-09606-7](https://doi.org/10.1007/s10985-023-09606-7) — `run_survival_lmtp` and `CompetingRiskSurvivalPolicy`
- Rosenblum & van der Laan (2010). TMLE of MSM parameters. *IJB*. [doi:10.2202/1557-4679.1238](https://doi.org/10.2202/1557-4679.1238) — repeated-outcome MSM
- van der Laan, Polley & Hubbard (2007); van der Laan & Rose (2011). Super Learner / TMLE — cross-fitted nuisances and targeting
- Cinelli & Hazlett (2020). Making sense of sensitivity. *JRSS-B*. [doi:10.1111/rssb.12348](https://doi.org/10.1111/rssb.12348) — omitted-confounder diagnostics

Related software: R [`lmtp`](https://cran.r-project.org/package=lmtp),
[`crumble`](https://cran.r-project.org/package=crumble),
[`medoutcon`](https://cran.r-project.org/package=medoutcon),
[`SuperLearner`](https://cran.r-project.org/package=SuperLearner),
[`tmle`](https://cran.r-project.org/package=tmle);
Julia [CausalDynamics.jl](https://github.com/SimonAB/CausalDynamics.jl),
[CausalMediation.jl](https://github.com/SimonAB/CausalMediation.jl),
[DAGMakie.jl](https://github.com/SimonAB/DAGMakie.jl),
[TMLE.jl](https://github.com/TARGENE/TMLE.jl).

## License

MIT License — see [LICENSE](LICENSE).

## Citation

See [CITATION.cff](CITATION.cff) or:

```bibtex
@software{causaltargeted2026,
  author = {Babayan, Simon A.},
  title  = {CausalTargeted.jl: Cross-fitted LMTP and targeted estimation},
  year   = {2026},
  doi    = {10.5281/zenodo.21703329},
  url    = {https://github.com/SimonAB/CausalTargeted.jl}
}
```
