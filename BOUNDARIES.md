# Package boundaries

**Design principles:** [DESIGN.md](DESIGN.md) · [shared](https://github.com/SimonAB/causal-dynamics-book/blob/main/packages/DESIGN_PRINCIPLES.md)

## CausalTargeted.jl (this package)

- Longitudinal prediction-powered inference estimates full-data estimating
  equation roots under sequential MAR and positivity. The analyst supplies
  admissible external predictions. The package fits observation models and
  propagates their uncertainty. It assumes independent subjects. It neither
  recovers MNAR outcomes nor establishes causal identification.

- Cross-fitted nuisances and SuperLearner stacks
- LMTP, sequential and survival LMTP, δ-grids, planning, parallel execution, run metadata
- **Repeated-outcome MSM** (`RepeatedOutcomeMSM` / `run_repeated_outcome_msm`):
  binary point treatment, several outcomes on the same units, joint IF
  covariance for unstructured ``τ(t)``
- **Parametric treatment×time MSM** (`ParametricRepeatedOutcomeMSM` /
  `run_parametric_repeated_msm`): GLS projection onto `:constant`,
  `:linear_time`, `:factor_time`, custom ``τ`` designs, or
  `:mean_treatment_time` (`target=:mean`)
- Sequential factor recodes and mixed continuous/categorical treatment histories via `SequentialPolicy.policies`
- Sequential certificate bridges (`plan_sequential`, `sequential_spec_from_identification`)
- Discrete-time survival and competing-risk cumulative incidence (`SurvivalPolicy`, `CompetingRiskSurvivalPolicy`, `run_survival_lmtp`) with continuous shifts or categorical recodes
- Covariate-conditional DiD, domain transport weights and augmented estimates (`domain_transport_weights`, `run_transport_dr`), and policy choice (`choose_policy`)
- Estimation under IV, front-door, proximal and partial-interference assumptions, and bounds under hidden confounding
- Joint sampling uncertainty for discrete LMTP contrasts aligned by independent-unit identifier, longitudinal PPI with its fitted correction, and partial interference with within-block centring. Targeted arm means weight peer assignments, whereas overall means weight the whole cluster.
- Synthetic DGPs for **package** tests
- Soft façades for mediation APIs (implementation in **CausalMediation.jl**)
- Internal **`CausalTargeted.MediationSPI`** submodule (not exported at top level): semver-tracked low-level contract for `CausalMediation.jl` (design/factor helpers, density-ratio and clever-covariate primitives, parallel RNG helpers, hierarchical Gaussian VI/PSIS internals, and mediation synthetic DGPs)
- Optional Makie MTP effect-curve plotting (`plot_mtp_curve` / `mtp_curve!` via `CausalTargetedMakieExt`); visualises already-estimated grids, does not estimate
- **Cluster-aware estimation:** `cluster=` on `run_repeated_outcome_msm` /
  `run_parametric_repeated_msm` for cluster-robust IF sandwich; consume
  CausalDynamics hierarchical DGPs (`RandomEffectSpec` / `:cluster` column).
  Sampling hierarchy ≠ LMM estimand
- **Optional MixedModels / profiled-NB2 backend** (weakdep extension
  `CausalTargetedMixedModelsExt`): `fit_profiled_nb2`, `mixed_g_computation`
  for static-treatment repeated outcomes. Parametric reference path; not the
  default for LMTP or MSM
- **Gaussian MMRM reference** (`fit_mmrm`, `run_mmrm`, `MMRMResult`): static
  treatment × visit Gaussian LMM; see [#25](https://github.com/SimonAB/CausalTargeted.jl/issues/25)
- **Outcome family plumbing** (`family_outcome` on LMTP runners;
  `suggest_family_outcome`, `validate_family_outcome`): binomial presence nuisances ([#34](https://github.com/SimonAB/CausalTargeted.jl/issues/34));
  Poisson / NB count nuisances and log-link TMLE on marginal mean ([#36](https://github.com/SimonAB/CausalTargeted.jl/issues/36))
- **LMTP uncertainty contract:** finite weight caps retain point fits but gate ordinary EIF output; uncapped inference is opt-in and restricted to supported discrete policies and unclamped constant-additive Gaussian shifts
- **Two-part hurdle LMTP** (`TwoPartInterventionalMean`,
  `run_two_part_discrete_lmtp`, `run_two_part_discrete_lmtp_contrast`): binomial
  presence + conditional Gaussian intensity ([#35](https://github.com/SimonAB/CausalTargeted.jl/issues/35))
- **Hurdle-aware CI testing** (`test_implied_hurdle_independences`,
  `local_markov_statements`): faithfulness checks for zero-inflated nodes ([#37](https://github.com/SimonAB/CausalTargeted.jl/issues/37))
- **Parametric formula g-computation** (`fit_parametric_gcomp`, `gcomp_mean`,
  `gcomp_contrast`, `gcomp_interaction`, `run_parametric_gcomp`): complete-case
  StatsModels GLM standardisation for categorical interventions and interactions
  ([#45](https://github.com/SimonAB/CausalTargeted.jl/pull/45)). Reference path
  beside cross-fitted `run_gcomp` / LMTP; not the default engine and not wired
  through `execute_estimand`

The exact Bayesian regression and policy-contrast APIs belong to CausalTargeted.
They condition on supplied target rows and declared constants, use a conjugate
Normal–inverse-Gamma prior, and return model-based credible intervals. Bayesian
Super Learner candidates supply posterior mean predictions only; their coefficient
covariance is not added to EIF covariance. Gaussian MAR outcomes use the
observed-data likelihood. Missing covariates and hard-clamped Bayesian contrasts
remain unsupported. `:identified` requires the default adjustment design; a
user-supplied basis stays `:user_assumed`.

The optional GraphPPL/RxInfer extension also owns Bernoulli-logit regression and
fixed-cohort Bayesian risk contrasts. Its Gaussian coefficient factor and LRVB
response are approximations; policy quantiles use a further Gaussian moment
approximation. Failed convergence or correction gates withhold uncertainty.
These fitted coefficient variances are not added to EIF uncertainty.

## CausalMediation.jl

- Interventional / natural / organic / controlled / recanting-twin mediation
- Numeric MTP and factor-`A` recodes (continuous `M`); `moc` on the numeric path
- `moc` intermediate-confounder targets and continuous-MTP point fits;
  inferential EIF support is currently restricted to static discrete arms,
  empty `moc` and the documented one-step contract

## CausalDynamics.jl

- Graphs, identification, `identify`, `IdentificationResult`, CDMs
- Temporal unrolling and temporal backdoor ID (support-agnostic: factor vs continuous `A` is an estimation-policy choice in CausalTargeted)
- Generative duals: `DoSequence` / `Policy`, not `DiscreteTreatmentPolicy`
- No cohort data, no R parity

## DAGMakie.jl / CausalWorkbench.jl

- `DAGMakie.jl` owns static causal diagram figures, editable `DAGState`, and the base Bonito studio (`dag_studio`)
- `CausalWorkbench.jl` mounts `dag_studio(state, df)` alongside data falsification and certificate-gated `CausalTargeted.jl` LMTP estimation (`estimate_from_workbench`, `screen_feasible_additive_shifts`), delegating estimation algorithms here

## Application layers (e.g. Sheep_VaccineCDCS)

- Data merge, registry TOML, dagitty strings from manuscripts
- Concordance vs reference implementations
- Manuscript drivers

## Missingness (Observable policies)

- Own cheap `handle_missing_data` strategies (`:drop`, `:ipcw`, `:impute`,
  `:ipcw_impute`) and record strategy / miss rates / optional PCH rung in
  result metadata
- Treat missingness as **stratum × rung**: Structural claims ($R$, MAR/MNAR)
  come from CausalDynamics certificates; Dynamical sequential/survival gaps
  are not the same object as static MAR-$Y$; this package implements the
  numerical Observable policy for the chosen estimand
- Survival *censoring* IPCW ≠ MAR missing terminal $S_T$
- Do not silently coerce `Missing` to `Float64`; call a documented strategy first
- Opt-in **posterior** path: `impute_posterior` (Gaussian MAR nested MC) and
  `run_lmtp_grid(...; imputation=draws)` with Rubin pooling. Not a default.
  Turing / RxInfer imputation backends deferred

## Out of scope (for now)

- Random-effects Super Learner as LMTP default (opt-in candidates may come later)
- Silent replacement of MSM ``τ(t)`` by BLUP partial pooling
- Nested discrete Super Learner as the LMTP classifier default (opt-in `nested_sl_candidate` only)
- Automatic MNAR identification; Turing / RxInfer posterior imputation backends
  (Gaussian MAR nested MC ships as opt-in `impute_posterior`)

Do not add paper-specific pathway names or biological concordance here.
