# Stress validation

Stress notebook for the owned Julia causal stack, organised as a CDCS
**analysis path**: Structural → Dynamical → Observable (across Pearl L1–L3),
then audit. The distinctive claim is typed integration with certificates — see
[ECOSYSTEM_COMPARISON.md](https://github.com/SimonAB/causal-dynamics-book/blob/main/packages/ECOSYSTEM_COMPARISON.md).

**Quarto notebook:**
[`docs/stress/stress_validation.qmd`](docs/stress/stress_validation.qmd)

**Deep SCM estimation sibling:**
[`docs/stress/deep_scm_estimation_stress.qmd`](docs/stress/deep_scm_estimation_stress.qmd)
(codes → mediation / LMTP; mechanisms in
[CausalDynamics STRESS.md](https://github.com/SimonAB/CausalDynamics.jl/blob/main/STRESS.md)).

**Missingness grid sibling:**
[`docs/stress/missingness_grid_stress.qmd`](docs/stress/missingness_grid_stress.qmd)
(Structural certificates, Dynamical sequential/survival, Observable strategies +
posterior). Posterior-only notebook:
[`docs/stress/missingness_posterior_stress.qmd`](docs/stress/missingness_posterior_stress.qmd).

```bash
cd docs/stress && quarto render stress_validation.qmd
cd docs/stress && quarto render deep_scm_estimation_stress.qmd
cd docs/stress && quarto render missingness_grid_stress.qmd
open stress_validation.html
```

Focused CDCS harness entry (edge unit suites + smoke functionality):

```bash
julia --project=. --threads=auto scripts/stress_harness/run_missingness_validation.jl
RENDER_STRESS=1 julia --project=. --threads=auto scripts/stress_harness/run_missingness_validation.jl
```

Activates the parent CDCS book `Project.toml` when present (Turing / RxInfer).
Chunks are split so figures and tables are the last value returned.

**Documenter summary:** [stress_validation.md](docs/src/stress_validation.md) ·
[online](https://simonab.github.io/CausalTargeted.jl/dev/stress_validation/)

**Harness:** [causal-dynamics-book/scripts/stress_harness](https://github.com/SimonAB/causal-dynamics-book/tree/main/scripts/stress_harness)

Fixtures: [`docs/data/`](docs/data/).

**2026-08-21:** Deep SCM estimation sibling rendered green
(`deep_scm_estimation_stress.qmd`; codes → mediation/LMTP/missing $Y$).
Mechanisms/L3 notebook: CausalDynamics `docs/stress/deep_scm_stress.qmd`.

**2026-08-19:** Categorical-treatment LMTP, sequential factor recodes, nested
eSL-inside-dSL, and interventional factor-`A` mediation (continuous `M`) have
recovery chunks in the notebook. Remaining: mediation PPL complete-case
bootstrap, sequential/survival Monte Carlo oracles, R `lmtp` concordance (see
`scripts/synthetic_benchmark/` in the book repo).

## Longitudinal prediction-powered inference

Run the focused oracle, derivative and coverage checks in the package environment
after instantiation. The optional regression alarm uses 200 independent panels.

```bash
UNIT_STRESS=1 julia --project=. --threads=auto test/test_ppi_validation.jl
```

From the CDCS checkout, run the simulation drivers below. The default pilot for
the two published designs checks code paths only. The reference setting uses
1,000 replicates at 5,000 and 50,000 subjects respectively. The latter is
computationally intensive because each trajectory fit can require 15 masks.

```bash
julia --project=. --threads=auto scripts/stress_harness/test_ppi_validation.jl
PPI_TIER=development PPI_WORKERS=4 julia --project=. --threads=auto scripts/stress_harness/run_ppi_validation.jl
PPI_TIER=reference PPI_WORKERS=4 julia --project=. --threads=auto scripts/stress_harness/run_ppi_validation.jl
STRESS_SEEDS=1000 julia --project=. --threads=4 scripts/stress_harness/run_ppi_surveillance.jl
STRESS_SEEDS=1000 julia --project=. --threads=4 scripts/stress_harness/run_ppi_dr.jl
```

The first simulation driver fingerprints the source and resumes matching
checkpoints. Select a single design with `PPI_STUDY=I` or `PPI_STUDY=II`.
The two other drivers require explicit `PPI_RESUME=1` for unchanged code.
Keep per-replicate data in the ignored harness output directory.
Summaries distinguish population truth from an unmasked sample estimate.
Inspect failed fits and support before comparing interval widths.
Coverage and bias flags at three Monte Carlo standard errors and standard
error ratios outside 0.9–1.1 warrant investigation across repeated runs.

The designs follow [Li, Chen & Wu (2026), §§5 and S5](https://arxiv.org/html/2612.15781v1).
We compare the paper's working-independence estimators and complete-data
benchmarks. Multiple imputation and exchangeable GEE are outside this comparison.
The second simulation assumes independent Bernoulli(0.5) treatment and standard
normal baseline risk where v1 omits these distributions. The separate DR driver
uses the history-dependent observation mechanism in S33 and a shared external
cohort of 200,000. Omitting the correction provides the misspecified comparator.
