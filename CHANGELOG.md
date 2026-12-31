# Changelog

All notable changes to CausalTargeted.jl will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.9.14] - 2026-12-30

### Added

- Per-policy weight diagnostics `propensity_diagnostics.by_policy` (`alpha0`, `alpha1`) in `run_partial_interference`, reporting `alpha`, `cluster_ess`, `max_weight_share`, `dominant_cluster`, and `n_dominant` alongside existing top-level fields.
- `on_missing_adjustment = :refuse` (default) / `:exploratory` in `run_estimation_plan` so missing certified adjustment columns halt automatically unless exploratory execution is explicitly requested.

### Fixed

- Validate `SelectionCertificate` `(treatment, outcome)` against the planned query in `plan_selection_estimation`.
- Guard `_nnloglik_fit` against floating-point Armijo line-search plateaus on small-$K$ folds and fall back to the best single base learner by log-loss (with a warning) in `_nnloglik_weights` if optimisation still fails.

## [0.9.13] - 2026-12-30

- Support GraphPPL 5 with RxInfer 6.4 alongside the earlier GraphPPL 4 integration.
- Expose `MediationSPI.psis_backend` so CausalMediation can record which PSIS smoother it uses.

## [0.9.12] - 2026-12-28

- Make both minima optional in `screen_feasible_additive_shifts` and add `loss_components` and `method`. Adaptive normalisation uses the full valid grid per direction before applying hard minima. Scored reports include each loss contribution. The magnitude-only default preserves the original report.
- Standardise direct and spillover effects over peers under targeted allocation. Preserve withheld inference, block centring, sampling units and identifier alignment in joint uncertainty.
- Simulate persistent site intercepts and zero-truncated counts. Correct known-site predictive covariance and logistic interval survival. Reject unknown treatment levels and withhold inference after failed fits.
- Make PSIS backend choice explicit and record its diagnostics. Reuse cluster indices, quadrature and predictor workspaces. Report Laplace curvature diagnostics.

## [0.9.11] - 2026-12-26

### Added

- **Pairwise multi-arm & targeted Bayesian contrasts** (#56):
  - `bayesian_arm_contrasts` accepts `pairwise = true` and custom `contrasts = [(a, b), ...]`, returning `contrast_pairs`, full joint covariance, and directional posterior probabilities `prob_lt` / `prob_gt`.
  - Exported `DynamicThresholdPolicy` / `dynamic_threshold_policy` and enabled both `DynamicThresholdPolicy` and `multiplicative_shift_policy` in `bayesian_policy_contrast`.
- **Counterfactual trajectory rollout adapters** (#39):
  - Extended `CausalDynamics.simulate_counterfactual_trajectories` for `BayesianClusterGCompFit` and `BayesianClusterHurdleFit` under shared parameter and exogenous draws.
- **Irregular-panel cluster hazard & saturating rebound** (#54):
  - Exported `BayesianClusterHazardFit`, `fit_bayesian_cluster_hazard` (15-point Gauss–Hermite cluster marginalisation + Laplace posterior with `:cloglog` `elapsed_days` offset and `:logit` links), and `bayesian_hazard_survival_contrast`.
  - Exported `BayesianSaturatingReboundFit`, `fit_bayesian_saturating_rebound`, and `bayesian_rebound_contrasts`.
- **Joint bivariate hierarchical cluster model** (#55):
  - Exported `BayesianBivariateClusterFit` and `fit_bayesian_bivariate_cluster` (`family2 = :gaussian` via exact 2×2 Woodbury marginal likelihood; `family2 = :poisson` via exact closed-form conditional Gaussian marginalisation + 15-point Gauss–Hermite), reporting posterior credible intervals and directional probabilities for cross-outcome correlations.

## [0.9.10] - 2026-12-25

### Added

- **Partial interference (`run_partial_interference`)**:
  - Added `blocks` keyword for block-stratified cluster-level M-estimation
    variance (block-demeaned cluster influence curves with `t(K - B)` critical
    values).
  - Added `allocation = :targeted` with `target_scores` and `target_strength`
    for within-cluster logistic-tilted trait-targeted allocation policies at
    target coverage `(alpha0, alpha1)`.
- **Bayesian cluster hurdle (`bayesian_arm_contrasts`)**:
  - Exported `bayesian_arm_contrasts` to evaluate joint multi-arm (`> 2` level)
    categorical or numeric arm contrasts (`arm - reference`) on shared
    posterior draws, returning per-arm means, `overall`/`presence`/`intensity`
    summaries, and full joint posterior covariance matrices.
- **Cross-package uncertainty bridges**:
  - Exported `joint_uncertainty_from_lmtp_contrast` and
    `joint_uncertainty_from_partial_interference` to construct
    `CausalDynamics.JointUncertainty` objects directly from
    `run_discrete_lmtp_contrast` and `run_partial_interference` outputs.

## [0.9.9] - 2026-12-25

### Added

- **Sequential & survival LMTP**: `run_sequential_lmtp` and `run_survival_lmtp`
  accept `cluster` (for cluster-robust EIF standard errors with `t(K - 1)`
  critical values) and `fold_groups` (for grouped cross-fitting).
- **Longitudinal VA-PPI**: `run_longitudinal_ppi` accepts `cluster` to sum
  subject-level influence curves within clusters for cluster-robust sandwich
  covariance.
- **Sensitivity analysis**: export `bias_to_null` (alias for
  `tipping_point_bias`), and add cluster-aware `df` and `n_clusters` keyword
  arguments to `partial_r2_calibration` and `sensitivity_report`.
- **Partial interference**: `run_partial_interference` now supports
  `handle_missing = :ipcw` (inverse-probability-of-observation weighting) and
  exposes `propensity_diagnostics` (`min_propensity`, `max_propensity`,
  `cluster_ess`, `max_weight_share`, `positivity_ok`).
- **Bayesian cluster g-computation & hurdle models**: built-in pure-Julia
  GPD PSIS tail smoother fallback (Zhang–Stephens / Vehtari et al. 2024) so
  `correction = :psis` works without loading `PSIS.jl`; exported
  `posterior_predictive` for `BayesianClusterHurdleFit` and
  `BayesianClusterGCompFit`; automatic categorical (`String`, `Symbol`,
  `CategoricalValue`) covariate encoding; and `offset = :empirical` in
  `bayesian_policy_contrast`.
- **Cross-package uncertainty**: `CausalDynamics.joint_uncertainty` bridges for
  `LongitudinalPPIResult`, `MixedGComputationResult`, and `MMRMResult`, plus
  exported `joint_uncertainty_from_hurdle` for combining two-part hurdle
  presence and intensity results.

### Changed

- **Sequential & survival LMTP**: add tiny-sample (`:insufficient_sample`)
  and severe cumulative weight-concentration (`:concentrated_weights` in
  `run_sequential_lmtp`) inference gating, withholding confidence intervals
  when cumulative weights concentrate or sample/cluster/fold-group counts are
  too small.
- **Longitudinal VA-PPI**: `ConditionalAcquisition` withholds standard errors
  and intervals (`:empty_numerator`) when the observed numerator is empty, and
  switches to boundary-aware logit or `[0, 1]`-clipped Wald intervals when
  linear bounds cross `[0, 1]` or the estimate lies on the boundary;
  `LogisticObservation` handles missing history covariates via mean imputation
  plus a missingness indicator.

## [0.9.8] - 2026-12-23

### Fixed

- `run_did_2x2`, `run_did_staggered` and `aggregate_did` no longer treat an arm
  with a single unit as having zero variance. The point estimate is unchanged,
  while `se` and interval bounds are now `NaN` (and `aggregate_did` reports
  `covariance_status = :unavailable`). Earlier versions understated the
  standard error in such designs, for example one treated state.

### Documentation

- Describe `lalonde_nsw.csv` as an observational comparison, not the experimental
  sample, and add the experimental fixture `nsw_experimental.csv`.
- Update the NHEFS case-study figures to the confounder set of *What If*.

## [0.9.7] - 2026-12-22

### Added

- `run_sequential_lmtp` exposes `cumulative_weight_diagnostics` (`ess`,
  `ess_fraction`, `max_weight`, `max_squared_weight_share`, `concentrated`,
  `warning_reason`) to flag severe cumulative weight concentration across visits.
- `run_survival_lmtp` exposes `out_of_range_estimate` and `interval_scale`
  (`:logit`, `:linear_clipped`, `:unavailable`) and warns when a fitted risk
  falls outside `(0, 1)` and falls back to linear clipped bounds.
- `run_lmtp_grid(...; retain_influence=true)` can retain labelled, row-aligned
  unit influences and point estimates for joint inference across supported
  unstratified continuous LMTP policies. Stratified and pooled-imputation
  retention remain unavailable.

### Documentation

- Distinguish per-visit and cumulative overlap in sequential LMTP. Explain
  the limits of Wald intervals and probability transformations for binary outcomes.
- Show how to check membership of a disconnected Anderson–Rubin set and
  distinguish empty sets from unavailable inference in IV simulations.

## [0.9.6] - 2026-12-20

### Added

- `run_iv_estimator` now returns an HC1 Anderson–Rubin confidence set and
  `wald_status`. The set can be empty, unbounded or disconnected. A singular
  first stage can leave the set informative even when 2SLS is undefined.
- `run_frontdoor_estimator` accepts `estimator = :linear_product` for a continuous
  mediator and outcome under additive linear models. This requires an explicit
  choice of estimator.

### Changed

- Frontdoor one-step results retain the point estimate but withhold ordinary
  standard errors and intervals when safeguards modify the score or the
  fitted Gaussian derivative weight lacks a finite second moment. Inspect
  `inference_status`, `score_diagnostics` and `gaussian_ratio_index`.
- `run_survival_lmtp` and `execute_estimand` now report delta-method logit-scale
  Wald confidence intervals (falling back to linear bounds clipped to `[0, 1]`
  outside `(0, 1)`) for `[0, 1]` survival and competing-risks cumulative
  incidence probabilities, avoiding boundary asymmetry under low incidence and
  heavy censoring.
- `run_frontdoor_estimator` applies a scale-relative `:degenerate_score`
  variance guard to both `:onestep` and `:linear_product`, withholding
  ordinary standard errors and intervals when centred influence contributions
  are constant or numerically indistinguishable from zero relative to the
  outcome scale.

## [0.9.5] - 2026-12-16

### Added

- EIF standard errors and confidence intervals for continuous and mixed-regime `run_sequential_lmtp`, plus `run_survival_lmtp` EIF SEs, time-varying censoring hazards, discrete recodes, and `CompetingRiskSurvivalPolicy`.
- Doubly robust covariate-conditional DiD (`run_did_2x2`, `run_did_staggered`) and covariate-conditional DR transportability (`run_transport_dr`).
- Sensitivity and partial-identification bounds (`marginal_sensitivity_bounds`, `rosenbaum_gamma_bounds`, `manski_bounds`).
- Identification-certified estimators for IV (`run_iv_estimator`), frontdoor (`run_frontdoor_estimator`), and proximal linear bridges (`run_proximal_gformula`), plus `plan_path_estimation` and partial interference (`run_partial_interference`).
- Expanded Documenter tutorials and API reference (`tutorial-designs.md`, `tutorial-event-time.md`, `api/causal_designs.md`).

### Changed

- Require `CausalDynamics` `0.10.2` for `FrontdoorQuery`, `InstrumentalVariableQuery`, and `ProximalQuery`.

## [0.9.4] - 2026-12-15

### Added

- Longitudinal PPI targets `VisitPairTransition` (joint transition probability) and `ConditionalAcquisition` (conditional acquisition probability with stacked-EIF delta-method influence functions) supporting `:wov`, `:va_ppi_f`, and `:va_ppi_m`.

### Changed

- Document hierarchical Bayesian cluster logistic calibration and nonlinear misspecification limits; cite Robins (1986) in `fit_bayesian_gcomp`.

## [0.9.3] - 2026-12-14

### Changed

- Allow CausalDynamics 0.10 alongside 0.9. The estimators and their defaults are unchanged.

## [0.9.2] - 2026-12-12

### Added

- Longitudinal prediction-powered inference for intermittent outcomes, with
  visit-set weighting, filtered and missing-exact references, known or fitted
  observation probabilities and joint subject-level inference. Includes an
  executable surveillance example and independent numerical checks.
- Experimental DR-VA-PPI for singleton linear scores with externally supplied
  conditional means and a separately estimated augmentation matrix.

## [0.9.1] - 2026-12-12

### Changed

- Require Julia 1.13+, CausalDynamics 0.9, and RxInfer 6.
- Drop soft `isdefined` guards for CausalDynamics selection and transition
  APIs; require those symbols directly.
- Keep optional learner backends (EvoTrees / MLJ) out of the core test group
  and assert that their extensions stay unloaded there.

## [0.9.0] - 2026-12-07

### Added

- **Selection-certificate → IPSW planning bridge (`plan_selection_estimation`,
  `selection_certificate` on `plan_targeted_estimation`):** gates estimation on
  `CausalDynamics.SelectionCertificate` recoverability and automatically
  propagates `handle_missing = :ipcw`, `weight_truncation = false`, and
  selection-adjustment covariates into analytic IPCW EIF estimation.
- **Δt-aware transition-panel bridge (`TransitionEstimationPlan`,
  `plan_transition_estimation`, `run_estimation_plan(::TransitionEstimationPlan)`):**
  connects `CausalDynamics.TransitionPanelSpec` / `build_transition_rows` to
  `:discrete_lmtp`, `:bayesian_cluster_hurdle` (with `:log_delta_t` effort
  offset), and `:cluster_permutation` with unit clustering.

## [0.8.0] - 2026-12-07

### Added

- **Log-normal positive-intensity hurdle family (#51):**
  `fit_bayesian_cluster_hurdle` now supports `family = :lognormal` (modelling
  `log(y) - offset` via `fit_bayesian_cluster_gcomp` with
  `exp(η + 0.5 * σ²)` back-transformation on shared posterior draws, supporting
  `offset`, `:psis`, and joint `overall` / `presence` / `intensity` contrasts).
- **Explicit permutation scope (#52):** `cluster_permutation_contrast` now
  accepts `permutation_scope = :global | :pairwise` and records
  `permutation_scope`, `min_attainable_p_value`, and `min_p_exceeds_alpha` in
  `ClusterPermutationResult.metadata`.
- **Analytic IPCW-augmented EIF variance & empty-baseline fast path (#53):**
  `run_discrete_lmtp`, `run_discrete_lmtp_contrast`, and
  `run_two_part_discrete_lmtp_contrast` now return valid unit and
  cluster-robust analytic SEs/CIs (`inference_status = :available`) under
  `handle_missing = :ipcw` / `:ipcw_impute` (when `weight_truncation = false`
  and positivity holds), plus an exact empty-baseline (`isempty(baseline)`)
  fast path avoiding cross-fitted SuperLearner / `NNloglik` instability.

## [0.7.0] - 2026-12-07

### Added

- **Blocked cluster permutation inference (`ClusterPermutationResult`,
  `cluster_permutation_contrast`):** exact or Monte Carlo cluster-level
  randomisation inference for cluster-assigned contrasts with optional block
  stratification.
- **Count and hurdle exposure/offset support:** `fit_bayesian_cluster_count`
  and `fit_bayesian_cluster_hurdle` now support explicit exposure/offset terms
  for rate-based count and hurdle models.

### Fixed

- Empty positive-only hurdle and discrete LMTP samples now return
  `inference_status = :empty_sample` with `NaN` estimate/uncertainty and
  `positivity.ok = false` instead of a vacuous `:trivial` zero contrast (#50).

### Changed

- Widened `CausalDynamics` compat to include `0.8`.

## [0.6.1] - 2026-12-05

### Changed

- Stress notebook GraphSCM example uses CausalDynamics `@scm` and
  `intervene(..., Do(:X => …))` (shared CDCS authoring vocabulary).
- Widened `CausalDynamics` compat to include `0.7`.

## [0.6.0] - 2026-12-03

### Breaking

- Exported `EstimationPlan`, `plan_targeted_estimation`, and
  `plan_session_estimation` directly from `CausalTargeted` and removed the
  legacy `CausalDynamics.EstimationPlan` fallback (requires `CausalDynamics`
  `0.6`). Default `skip` in `plan_targeted_estimation` is now `Symbol[]` to
  match `CausalDynamics.resolve_panel_query`.
- Retired deprecated `:crumble` engine alias (`normalize_engine`,
  `run_crumble_*`, `build_crumble_fold_cache`); use `:mediation` and
  `CausalMediation.run_mediation` / `run_mediation_grid`.
- Retired deprecated `:discrete` Super Learner metalearner alias (use `:nnls`
  or `:cv_selector`).

### Performance

- Eliminated `Core.Box` in `run_lmtp_grid`, optimised DiD lookup, shared
  `_complement_indices` via `MediationSPI`, and pruned dead code.

## [0.5.3] - 2026-11-28

### Added

- Add the unexported `CausalTargeted.MediationSPI` internal submodule exposing
  the semver-tracked low-level helper contract consumed by `CausalMediation.jl`,
  documented in `DESIGN.md`, `BOUNDARIES.md`, and the Documenter API reference.
- Add `Aqua.jl` quality checks (`test/test_aqua.jl`), Julia `1.12` coverage in
  the main CI matrix, and a `core-only` extensions-unloaded test suite
  (`test/run_core_tests.jl`) and CI job.

### Fixed

- Propagate unloaded-extension errors loudly for all nine MLJ/MLJFlux Super
  Learner candidates (`:mlj_logistic`, `:mlj_mlp`, `:mlj_nn_binary`,
  `:mlj_ridge`, `:mlj_lasso`, `:mlj_elasticnet`, `:glmnet`, `:glmnet_lasso`,
  `:glmnet_ridge`) rather than silently falling back to `:mean` or `:logistic`,
  while retaining `@debug`-logged fallbacks for genuine numerical fit failures.
- Add `@debug` logging to silent `catch` fallbacks in
  `src/learners/adapters/glm_count_adapters.jl` and
  `src/learners/multinomial_sl.jl` (and rethrow unloaded-extension errors in
  multinomial wrapped fits).

### Changed

- Tighten `CausalMediation` `[compat]` to `"0.3"` and remove duplicate
  `CategoricalArrays` and `SpecialFunctions` entries from `[extras]` /
  `[targets].test` in `Project.toml`.
- Update `README.md`, `CITATION.cff`, `.zenodo.json`, `REGISTRATION.md`,
  `src/lmtp/lmtp_grid.jl`, and `docs/src/stress_validation.md` to remove stale
  version/mediation claims and monorepo-specific wording.

## [0.5.2] - 2026-11-26

### Performance

- Reimplement `_nonneg_ls_weights` in Gram-matrix form and guard weighted GLM
  Armijo backtracking against `Float64` rounding stalls while eliminating
  `Core.Box` captures in weighted GLMs.
- Cache `δ`-invariant exponential-tilting nuisance components across tilt grids
  and add `compute_bootstrap = false` to skip unnecessary multiplier bootstrap
  draws when only point/Wald summaries are needed.
- Precompute fold nuisances in `LMTPFoldCache` and remove redundant dead-slice
  work across folds; add `_complement_indices` to avoid repeated index
  allocations.
- Make `multiplier_simultaneous_critical` zero-allocation, switch binomial
  `_weighted_intercept_tilt` to safeguarded Newton updates, and rewrite
  `studentised_multiplier_ci` and `_feasible_gaussian_ratio` as single-pass
  Rademacher / scalar loops.
- Parameterise `CovariateSchema{T}` for concrete field types and add a
  `PrecompileTools` precompile workload to reduce time-to-first-execution
  (TTFX).

### Fixed

- Forward `:policy` through `execute_estimand` so custom policy specifications
  are preserved during plan execution.
- Salt classifier RNG streams per fold in `lmtp_components_from_cache` for
  independent, reproducible fold-level draws.
- Clamp count predictions under the `:eif` estimator path in
  `lmtp_tmle_policy_mean`.
- Apply unstratified MAR IPCW TMLE fluctuation weights correctly in
  `repeated_outcome_msm.jl`.

### Changed

- Unify `_shared_fold_lmtp_components` onto `LMTPFoldCache` and introduce an
  `AbstractMTPPolicy` / `AbstractContinuousPolicy` polymorphic dispatch
  hierarchy.
- Organise `src/` into 10 domain subdirectories, centralise all 229 public
  exports and top-level `using` statements, and decompose mega-files
  (`exponential_tilt`, `discrete_lmtp`, `lmtp_tmle`, `parametric_gcomp`,
  `mtp_learner_adapters`, `synthetic`, `ext/nb2_*`, and `bayesian_common` +
  `bayesian_cluster_hurdle`).
- Concretely type fields of `MixedGComputationResult` and
  `NB2RandomInterceptModel`.
- Remove unused `StatsBase` dependency, promote `SpecialFunctions` to `[deps]`,
  and add `PrecompileTools` to `[deps]`.

## [0.5.1] - 2026-11-25

### Added

- Add feasible additive shifts for continuous LMTP (`FeasibleAdditiveShiftPolicy`,
  `feasible_additive_shift_policy`; PR #48) supporting prespecified-SD shifts
  within eligibility bounds `[L, U]` with exact Gaussian density ratios,
  `effective_shift` reporting, explicit truncation rejection, and structured
  failure metadata.
- Add range-adaptive proportional headroom shifts for continuous LMTP
  (`ProportionalHeadroomPolicy`, `proportional_headroom_policy`) that contract
  exposures in `[L, U]` by a fraction `delta` in `(-1, 1)` of their remaining
  headroom without boundary clamping, using a single-branch Gaussian density
  ratio with Jacobian `1 / (1 - |delta|)`.
- Add bounded exponential-tilting stochastic interventions
  (`ExponentialTiltPolicy`, `exponential_tilt_policy`, `tilt_score`,
  `tilt_weight_bounds`, `estimate_exponential_tilt`, and
  `studentised_multiplier_ci`) integrated with `run_lmtp_grid`. Uses the bounded
  smooth tilt score `ϕ(a) = M tanh((a - c) / M)` for guaranteed density-ratio
  bounds `exp(-2 |δ| M) ≤ H_δ(A, W) ≤ exp(2 |δ| M)`, strictly convex
  calibration-balanced normalisers, canonical-link TMLE outcome targeting, and
  dual-axis EIF inference reporting both the outcome contrast `τ(δ)` and
  realised exposure shift `Δ(δ)` with Wald and studentised multiplier bootstrap
  intervals.
- Add qualified `CausalTargeted.EstimationPlan` and `plan_targeted_estimation`
  for temporal causal estimation planning alongside the `CausalDynamics`
  estimation-plan bridge.

### Changed

- Support EvoTrees 0.19 and 0.20 and use the matrix training API for both
  EvoTrees Super Learner candidates.
- Split Super Learner adapters (`src/mtp_learner_adapters.jl`) and metalearners
  (`src/mtp_metalearners.jl`) out of `src/mtp_learners.jl` with no public API
  changes.

### Documentation

- Add a biologist orientation guide (`docs/src/orientation.md`) with worked
  examples in `docs/src/getting-started.md`.
- Overhaul the Documenter manual structure with split topic API pages covering
  all public exports and enforced `checkdocs`.
- Add a continuous shift and exponential-tilting guide
  (`docs/src/continuous_policies.md`) and update the orientation guide,
  small-sample checklist (`docs/src/small_n.md`), and stress validation table
  (`docs/src/stress_validation.md`).

### Validation

- Close Bayesian Phases 3A–5 validation and archive results in
  `docs/validation/bayesian-phase4-pilot-20261121/`,
  `docs/validation/bayesian-phase4-main-500-20261121/`, and
  `docs/validation/bayesian-phase5-heldout-20261121/`, together with
  `docs/BAYESIAN_VALIDATION_PROTOCOL_V3.md`, updated operating-boundary
  documentation, and CI contract tests.

## [0.5.0] - 2026-11-20

### Added

- Add hierarchical one-level random-intercept Gaussian g-computation:
  `ClusterGaussianPrior`, `BayesianClusterGCompFit`,
  `fit_bayesian_cluster_gcomp`, and
  `bayesian_policy_contrast(::BayesianClusterGCompFit, ...)`. Uses structured
  variational inference `q(β, b) q(σ_ε⁻²) q(σ_b⁻²)` with exact
  Schur-complement block algebra, exact affine prior transformation, and
  `:individual` or `:cluster` marginal weighting integrating over the cluster
  random-effect distribution.
- Add hierarchical one-level random-intercept Bayesian logistic regression:
  `ClusterLogisticPrior`, `BayesianClusterLogisticFit`,
  `fit_bayesian_cluster_logistic`, and
  `bayesian_policy_contrast(::BayesianClusterLogisticFit, ...)`. Uses
  Jaakkola–Jordan weighted Schur-complement structured VI `q(β, b) q(σ_b⁻²)`,
  25-node 1D Gauss–Hermite marginalisation over `b_k ~ Normal(0, σ_b²)`
  (distinct from conditional `b_k = 0`), and Student-$t$ proposal PSIS
  refinement (`correction = :psis`) with 21-node adaptive Laplace-centred 1D
  Gauss–Hermite marginalised cluster log-likelihoods.
- Add hierarchical one-level random-intercept Bayesian count (`:poisson`,
  `:nb2`, standard and zero-truncated) and two-part hurdle models:
  `ClusterCountPrior`, `BayesianClusterCountFit`, `fit_bayesian_cluster_count`,
  `ClusterHurdlePrior`, `BayesianClusterHurdleFit`,
  `fit_bayesian_cluster_hurdle`, and `bayesian_policy_contrast` overloads. Uses
  weighted Schur-complement structured Laplace–Gaussian VI, exact log-normal
  (`exp(η + 0.5 σ_b²)`) and 25-node 1D Gauss–Hermite marginalisation, joint
  `overall`/`presence`/`intensity` hurdle contrasts, and Student-$t$ PSIS
  refinement (`correction = :psis`).
- Add optional `CausalTargetedPSISExt` (`using PSIS`, requested via
  `correction = :psis`) for Pareto-smoothed importance sampling refinement of
  global parameters, with operational gates (`khat < 0.7`, `ess >= 400`,
  `mcse / sd <= 0.05`) that withhold intervals and covariance on failure without
  silently falling back to raw VI.
- Report pointwise Monte Carlo confidence bounds for Bayesian logistic policy
  interval endpoints through `endpoint_mc_bounds`, controlled by `mc_level`.
  These describe finite-draw precision conditional on the selected Gaussian
  moments, separately from posterior uncertainty and approximation error.
- Add independent probability-space reference checks, shared-data prior
  sensitivity experiments, and end-to-end finite-draw public API validation.

### Fixed

- Avoid Julia 1.13 compiler-specialisation blow-up on nested multi-argument
  `quadgk` calls in `test/logistic_tail_reference.jl` by splitting integration
  intervals via a single two-endpoint call site.

### Development

- Print and flush test-import and per-file progress, with elapsed times and
  exception details. Long compilation or numerical checks remain visible
  before the final test summary; test failures retain their original semantics.

### Validation

- Archive Stage 2 1,000-replication Bayesian validation summaries in
  `docs/validation/bayesian-main-1000-20261119/` (prior-predictive
  calibration across 12,000 datasets and paired fixed-parameter factorial
  comparisons across 288,000 rows).
- Add reproducible bivariate logistic policy calibration: 7,000 datasets,
  independent adaptive posterior references, paired VI/LRVB comparisons,
  explicit failure denominators and archived numerical diagnostics.
- Account for inner quadrature errors in the test reference and verify
  frequency-compressed Bernoulli likelihoods against unfolded observations.
- Add lightweight calibration/checkpoint contract tests to CI. Production
  estimators and package dependencies are unchanged.

## [0.4.2] - 2026-11-13

### Fixed

- Keep prior-only bivariate adaptive normalisation on the same density scale
  as coefficient tails and moments.
- Raise the default Bayesian logistic `maxiter` from 200 to 1000 so poorly
  scaled continuous predictors (e.g. gram-scale Twins `weight_gap`) can reach
  the Jaakkola fixed point without withholding uncertainty.

### Documentation

- Strengthen logistic posterior-accuracy fixtures against independent
  Gauss–Hermite quadrature: near-collinear designs, strong priors, moderately
  scaled predictors, gram-scale reference failure, and Gaussian interval
  content versus the reference posterior (not only moment propagation).
- Label Hermite grid-tail diagnostics as exploratory until interval masses and
  endpoints are separately refined. Correct rescaling advice: transforming the
  prior with the predictors preserves the prior-centred quadrature rule rather
  than repairing its resolution.
- Validate coefficient and policy interval probabilities on near-collinear,
  strong-prior and moderately scaled fixtures with nested adaptive QuadGK,
  refining the actual raw VI and LRVB interval contents and Gaussian-law
  policy endpoints separately. Withhold approximation comparisons on failed
  gates and retain explicit failure and availability counts, including cases
  where LRVB adds little to interval content.

## [0.4.1] - 2026-11-12

### Logistic inference

- Add optional GraphPPL/RxInfer Bernoulli-logit inference with an explicit
  Gaussian prior, Pólya–Gamma variational updates and checked LRVB covariance.
- Add approximate nonlinear fixed-cohort policy contrasts with shared draws,
  paired grid covariance and Monte Carlo diagnostics. Failed convergence or
  covariance checks withhold uncertainty without silently using raw covariance.
- Validate logistic coefficient tails by independent adaptive integration;
  retain unchecked grid-tail coverage only as exploratory diagnostics.

### Bayesian estimation

- Add exact Gaussian conjugate regression, fixed-cohort policy contrasts with
  joint Student-t uncertainty, explicit MAR outcomes and predictive draws.
- Add a posterior-mean Gaussian Super Learner candidate, with separate fitted
  state and no coefficient covariance added to EIF standard errors.
- Record graph identification separately from user-assumed outcome-model
  adequacy. A custom basis retains a conservative `:user_assumed` summary while
  preserving the validated graph status and certificate.
- Record posterior-CDF deciles beside the Gaussian coverage table so the
  prior-predictive check and the fixed-parameter shortfall stay distinguishable.
- Reject factual or assigned discrete treatment levels absent from the fitted
  support in both Bayesian regression paths, including numeric levels.

### Added

- Smooth, invertible bounded logit-shift policies for continuous LMTP grids,
  with uncapped Gaussian EIF intervals when their regularity conditions hold.

### Changed

- Hard-clamped continuous LMTP shifts now warn that boundary point masses make
  ordinary nonparametric EIF intervals unavailable; nonzero-shift intervals
  remain withheld.

## [0.4.0] - 2026-11-08

### Breaking

- Removed the redundant `prepare_clever_covariate_cv` wrapper; call
  `cv_select_truncation` and take its second result for the selected weights.

- Finite LMTP weight caps continue to return point estimates but no longer label
  ordinary EIF standard errors or limits as available. Such results use
  `inference_status=:truncated_weights` with `NaN` influence curves and limits.
  `weight_truncation=false` requests uncapped inference only for supported
  finite-support discrete policies and unclamped constant-additive Gaussian
  shifts; learner-level numerical guards remain active. This gate does not
  promise bitwise preservation of prior releases' points: targeting and
  nuisance-cache corrections can change fitted values independently.
- Cell-only staggered DiD summaries without unit influence contributions now
  report unavailable inferential SEs (`covariance_status=:unavailable`). The
  prior independence approximation is retained as a separate diagnostic field.
- Plug-in `run_gcomp(...; n_boot=0)` no longer labels fitted-prediction
  variation as an inferential SE. SE/limits are `NaN`; `prediction_se` is a
  diagnostic. Explicit binary `estimator=:onestep` supplies an inexpensive
  matched AIPW estimate and influence-function interval.
- Continuous sequential/survival and continuous point-intervention helpers
  retain point estimates but return unavailable inferential SEs and a reason.

- Renamed numeric LMTP density-ratio kwargs `shift_policy` → `shift_amount`
  (scalars; `ShiftPolicy` types and `additive_shift_policy` unchanged).
- Mediation façades are **not** exported (`run_mediation_grid`,
  `MediationContrast`, `ScalarMediation`, stability helpers, …). Use
  **CausalMediation.jl**. In-module shims remain for `execute_estimand` when
  the weakdep is loaded.
- Unexported discovery / hurdle-CI helpers and synthetic oracle drivers
  (`adjustment_set_disagreement`, `IndependenceStatement`,
  `truth_shift_effect`, …); call as `CausalTargeted.…` when needed.
- Exported `IdentificationCertificate` alongside `identification_certificate`.

### Changed

- Share cross-fitting and truncation-bound helpers across estimator paths;
  retain the numeric conversion of treatment targets at the public entry points.

- LMTP targeting now uses separate weighted-intercept fluctuations for both
  policy arms and the full updated arm influence curves. Cached outcome and
  exposure fits reuse one outer fold partition.
- Gaussian Super Learner retains normalised NNLS only when its out-of-fold
  squared prediction loss is no greater than the best candidate's loss;
  otherwise it selects that candidate. This guards against degradation caused
  by normalising unconstrained coefficients and can change fitted points.
- Correct classifier odds to policy/observed density; discrete contrasts share
  outcome fits and retain paired covariance. Preserve IPCW-weighted cluster
  covariance, original-row alignment and cluster-aware folds.
- Centre multiplier columns internally; count bootstrap failures, enforce a
  minimum successful fraction and resample distinct cluster-copy identifiers.
- Zero NNloglik coefficients now predict `logistic(0) = 0.5`, rather than
  a spurious probability zero that caused extreme propensity weights.
- Reject positivity-invalid bootstrap draws; refit missing-data processing in
  plug-in g-computation resamples instead of holding response weights constant.
- Gaussian MAR imputation draws coefficients and residual variance. Rubin
  pooling uses finite-imputation t limits and does not claim simultaneous bands.
- Staggered DiD aggregation includes shared-control/repeated-unit covariance.
- Discrete sequential LMTP uses all time-specific cumulative density ratios.
  Backward nuisance fits stay within outer training folds; deterministic policy
  support zeros remain zero, with baseline policy context preserved.
- Prespecify grid truncation by default. Clamped-policy ordinary EIF intervals
  are unavailable; variance-only cap selection remains an opt-in point-fit heuristic.

- Allow RxInfer 6 in the unified-stack test environment, alongside 4 and 5.
  This remains a test dependency rather than an estimation backend dependency.
- Clarity tests: export diet (mediation / discovery stay unexported;
  `IdentificationCertificate` public) and `shift_amount` vs legacy
  `shift_policy` kwarg refusal on cache and `lmtp_tmle_contrast`.
- Slim covariate-schema kitchen-sink paths; deepen certificate metadata
  asserts; gate multi-seed / large-n recovery, missing-strategy matrix, and
  MixedModels/NB2 recovery blocks behind `UNIT_STRESS=1` (alias `CT_UNIT_STRESS`).
- Getting started, methods, and Apodemus stress examples declare
  `temporal_support = FromOnsetSupport(...)` instead of
  `temporal_mode = :enduring | :occasion`.
- Home / getting-started prose avoids “enduring policy” as ontology; prefer
  persistent policy identity in provenance.
- CircVax sheep smoke freeze ATE ≈ −2248.6 (seed 44, `:glm`/`:mean`).
- Apodemus stress discovery prefers checkouts that contain
  `src/ApodemusCausal.jl` (often under `Rodents/…`).
- **Breaking:** `run_estimation_plan` refuses plans with `identifiable = false`
  by default (`on_unidentified = :refuse`) instead of warning and proceeding.
  Pass `on_unidentified = :exploratory` to run anyway; results now carry
  `identifiable` and `identification_status` (CausalDynamics
  `IDENTIFICATION_STATUSES`) so the claim's status travels with the estimate.
- NAMING / module docs: mediation ownership is CausalMediation; Policy taxonomy
  linked from DESIGN_PRINCIPLES.

### Added

- Certificate metadata includes CausalDynamics `semantic_fingerprint` and
  `identification_status` when present on `IdentificationResult`.

### Fixed

- Posterior MAR imputation fits categorical predictors once on observed-outcome
  rows and reuses that schema for missing rows, avoiding category recoding and
  design-width mismatches while retaining explicit errors for unseen levels.
- Parametric g-computation uses `GLM.predict` so CausalDynamics / StatsAPI
  `predict` exports cannot shadow the fitted GLM.
- Hurdle CI faithfulness checks only contemporaneous `[1]` statements; a T=1
  unroll must not treat `fec[0]` as the same column as `fec[1]`.

## [0.3.29] - 2026-09-05

### Compatibility

- Require CausalDynamics 0.4.7 or later for the `CDMProvenance` certificate API.

### Added

- **Parametric formula g-computation ([#45](https://github.com/SimonAB/CausalTargeted.jl/pull/45)):**
  `fit_parametric_gcomp`, `gcomp_mean`, `gcomp_contrast`, `gcomp_interaction`,
  `run_parametric_gcomp`, and `bootstrap_gcomp_interaction`. Complete-case
  StatsModels GLM standardisation for categorical interventions and formula
  interactions (Gaussian / binomial / Gamma / `:negbin`), with HC3 + delta-method
  inference. Separate from cross-fitted `run_gcomp` and LMTP; not an
  `execute_estimand` path. Coverage: `test/test_parametric_gcomp.jl`.

## [0.3.25] - 2026-08-30

### Added

- **ZINB learners ([#40](https://github.com/SimonAB/CausalTargeted.jl/issues/40)):**
  `:zeroinflated_nb` Super Learner and `family_outcome = :zeroinflated_nb` on
  count LMTP paths (logistic inflation + profiled NB composite mean).

## [0.3.24] - 2026-08-30

### Added

- **`run_estimation_plan` structural skip ([#26](https://github.com/SimonAB/CausalDynamics.jl/issues/26)):**
  throws when `EstimationPlan.estimability === :structural_skip`.

## [0.3.23] - 2026-08-30

### Added

- **Hurdle CI lag colmaps ([#43](https://github.com/SimonAB/CausalTargeted.jl/issues/43)):**
  `hurdle_colmap_presence_intensity`, `hurdle_colmap_grid_arm`,
  `hurdle_colmap_lag_panel`.

## [0.3.22] - 2026-08-30

### Added

- **Bootstrap LMTP ([#42](https://github.com/SimonAB/CausalTargeted.jl/issues/42)):**
  `bootstrap_discrete_lmtp_contrast` and `bootstrap_two_part_discrete_lmtp_contrast`
  (row/cluster resample, percentile CI).

## [0.3.21] - 2026-08-30

### Added

- Session-slice integration tests with `plan_session_estimation` / `session_slice`.

## [0.3.20] - 2026-08-30

### Added

- **Continuous count `run_lmtp_grid` ([#41](https://github.com/SimonAB/CausalTargeted.jl/issues/41)):**
  verified count targeting path with `family_outcome = :poisson | :negbin`.
  Closes [#36](https://github.com/SimonAB/CausalTargeted.jl/issues/36) Phase A+C.

## [0.3.19] - 2026-08-30

### Added

- **`run_estimation_plan` family handoff ([#44](https://github.com/SimonAB/CausalTargeted.jl/issues/44)):**
  merges planner `family_outcome` with `recommend_run_options` / count learners.

## [0.3.18] - 2026-08-30

### Added

- **Count outcome LMTP (Phase A, #36):** `:poisson` and `:negbin` Super Learner
  families with `:glm_poisson` / `:glm_nb` learners (profiled NB θ per fold);
  `family_outcome = :poisson | :negbin` on discrete LMTP runners; log-link TMLE
  targeting on the count scale; `suggest_family_outcome` count heuristics;
  `recommend_count_learners` / count-aware `recommend_run_options`. Coverage:
  `test/test_count_lmtp.jl`.

## [0.3.17] - 2026-08-30

### Added

- **`run_estimation_plan`:** execute a CausalDynamics `EstimationPlan` on a wide
  panel (`:discrete_lmtp`, `:two_part_discrete_lmtp`); pairs with Dynamics panel
  bridge ([#32](https://github.com/SimonAB/CausalTargeted.jl/issues/32)).
- **Panel path regression tests:** `test/test_panel_path.jl` — CDM → planner →
  LMTP recovery and hurdle two-part path ([#33](https://github.com/SimonAB/CausalTargeted.jl/issues/33)).
- **Panel bridge docs:** [methods.md](docs/src/methods.md) engine handoff table;
  Apodemus stress uses `run_estimation_plan`.

## [0.3.16] - 2026-08-30

### Added

- **Gaussian MMRM reference path** ([#25](https://github.com/SimonAB/CausalTargeted.jl/issues/25)):
  `fit_mmrm`, `run_mmrm`, `MMRMResult` in `CausalTargetedMixedModelsExt`.
  Coverage: `test/test_mmrm.jl`; stress: `docs/stress/mmrm_stress.qmd`.
- **`family_outcome` on LMTP runners** ([#34](https://github.com/SimonAB/CausalTargeted.jl/issues/34)):
  binomial outcome nuisances for presence endpoints; `suggest_family_outcome`,
  `validate_family_outcome`; `recommend_run_options(...; outcome=)`.
- **Two-part hurdle discrete LMTP** ([#35](https://github.com/SimonAB/CausalTargeted.jl/issues/35)):
  `TwoPartInterventionalMean`, `run_two_part_discrete_lmtp`,
  `run_two_part_discrete_lmtp_contrast`; `execute_estimand` engine
  `:two_part_discrete_lmtp`. Stress: `docs/stress/hurdle_panel_stress.qmd`.
- **Hurdle-aware conditional independence testing** ([#37](https://github.com/SimonAB/CausalTargeted.jl/issues/37)):
  `test_implied_hurdle_independences`, `local_markov_statements`,
  `IndependenceStatement`, `default_hurdle_label_to_col`. Coverage:
  `test/test_hurdle_ci.jl`.
- **Outcome routing docs:** [methods.md](docs/src/methods.md) table linking
  hurdle, MMRM, MSM, NB2 g-comp, and planned count LMTP ([#36](https://github.com/SimonAB/CausalTargeted.jl/issues/36)).

- **`run_discrete_lmtp_contrast`:** static arm contrast (e.g. SS vs R) from two
  discrete LMTP fits ([#28](https://github.com/SimonAB/CausalTargeted.jl/issues/28)).
- **Apodemus panel stress:** `docs/stress/apodemus_panel_stress.qmd` (synthetic
  default; optional private data via `APODEMUS_CAUSAL_HOME`).
- **Gaussian MMRM stress:** `docs/stress/mmrm_stress.qmd`.
- **Hurdle panel stress:** `docs/stress/hurdle_panel_stress.qmd`.
- Regression tests: three-arm cross-fold fixture ([#31](https://github.com/SimonAB/CausalTargeted.jl/issues/31)),
  `DiscreteTimeCDM` → discrete LMTP recovery ([#33](https://github.com/SimonAB/CausalTargeted.jl/issues/33)).

### Fixed

- **`test_mixedmodels.jl`:** qualify `MixedModels.fit` to avoid ambiguity with MLJ
  exports (Julia 1.12 CI).

- **Optional MixedModels / profiled-NB2 backend** (`CausalTargetedMixedModelsExt`):
  `fit_profiled_nb2`, `mixed_g_computation`, and related types for
  static-treatment repeated-outcome standardised contrasts (Gaussian LMM,
  fixed-shape NB2 GLMM, dedicated estimated-shape NB2 random-intercept fitter).
  Weakdeps: MixedModels, FastGaussQuadrature, NLopt, SpecialFunctions.
  Parametric reference path beside MSM / LMTP; not a default estimand swap.
  Coverage: `test/test_mixedmodels.jl`, `test/test_profiled_nb2.jl`.

## [0.3.13] — 2026-08-25

### Added

- **Cluster-robust MSM covariance:** `cluster=` on `run_repeated_outcome_msm`
  and `run_parametric_repeated_msm` (column symbol or id vector). Point
  estimates unchanged; ``\\widehat{\\Sigma}`` uses the cluster sandwich
  (`covariance_kind = :cluster`). Sampling hierarchy ≠ LMM / BLUP.
  Coverage: `test/test_repeated_outcome_msm.jl`. Stress hand-off:
  CausalDynamics `docs/stress/hierarchy_stress.qmd`; Documenter link in
  [stress_validation.md](docs/src/stress_validation.md).

## [0.3.12] — 2026-08-25

### Added

- **Parametric treatment×time MSM:** `ParametricRepeatedOutcomeMSM`,
  `run_parametric_repeated_msm` (GLS projection of unstructured IF estimates;
  designs `:constant`, `:linear_time`, `:factor_time`, custom ``τ`` matrices,
  `:mean_treatment_time` with `target=:mean`). Engine `:parametric_msm`.
  Synthetic gate `simulate_mean_treatment_time_msm`. Coverage:
  `test/test_parametric_msm.jl`.

## [0.3.11] — 2026-08-25

### Added

- **Repeated-outcome MSM (point treatment):** `RepeatedOutcomeMSM`,
  `run_repeated_outcome_msm`, and `msm_contrast` estimate the profile
  ``τ(t) = E[Y_t | do(A=1)] - E[Y_t | do(A=0)]`` with a **joint** influence-function
  covariance (shared cross-fit propensity; per-outcome Q). Engine
  `:repeated_msm`. Synthetic gate `simulate_repeated_outcome_ate`; ID helper
  `identify_repeated_outcomes`. Long tables pivot with `unstack_repeated_outcomes`.
  Default `estimator=:tmle` (per-fold clever-covariate fluctuation); `:eif` is
  untargeted AIPW. Missingness uses a shared complete-profile ``R`` (outcomes are
  not imputed). Coverage: `test/test_repeated_outcome_msm.jl`,
  `test/test_missing_strategies_matrix.jl`, recovery scenario
  `:repeated_outcome_ate`.

- `MissingDataResult` from `handle_missing_data` (destructuring of
  `data, weights, extra` unchanged) with `meta` recording `strategy`, miss
  rates, optional PCH `rung`, and `time_indexed`. `complete_numeric_column`
  refuses silent `Missing` → `Float64`. Coverage: `test/test_missing_data.jl`.
  BOUNDARIES / methods document stratum × rung missingness.
- Phase 2: LMTP / g-comp / sequential / discrete / survival runners attach
  missingness metadata (`missingness_metadata` / `with_missingness`); survival
  docs distinguish censoring IPCW from MAR missing `S_T`. Estimand × strategy
  matrix tests in `test/test_missing_strategies_matrix.jl`.
- `mar_set(id)` reads MAR conditioning sets from CausalDynamics
  `IdentificationResult.missingness` (Phase 3 adapter).
- Phase 4: `ImputationDraws`, `impute_posterior` (Gaussian MAR nested MC),
  `pool_lmtp_grids`, and `run_lmtp_grid(...; imputation=)` with Rubin pooling.
  Coverage: `test/test_posterior_imputation.jl`; stress notebook
  `docs/stress/missingness_posterior_stress.qmd`. Turing/RxInfer backends deferred.
- Phase 5: Deep SCM estimation stress adds raw-assay missing → drop → encode →
  LMTP ledger rows (`chunk-raw-assay-missing-encode`).
- Missingness edge / grid validation: `test/test_missingness_edge_cases.jl`
  (all strategies on g-comp / sequential / survival / discrete / mediation;
  posterior and Dynamics→LMTP bridge); stress notebook
  `docs/stress/missingness_grid_stress.qmd` and Documenter page
  `docs/src/stress_missingness.md`.
- **Documentation:** narrative [Missingness](docs/src/missingness.md) page
  (Observable strategies, estimand families, certificates, posterior imputation).

## [0.3.10] - 2026-08-18

### Added

- `estimand_from_query` maps `InterventionalPolicyQuery` with a
  `DiscreteTreatmentPolicy` to `DiscreteInterventionalMean`. `TemporalEffectQuery`
  still defaults to `LongitudinalPolicy`; pass `policies` and wide `treatments`
  for `SequentialPolicy`.
- Sequential LMTP recovery test against a CausalDynamics integer-coded `Policy`
  recode (`2 → 1`); `CDMPanel` stays `Float64`, treatments are `Int` at the
  estimator boundary.
- `nested_sl_candidate` for Phillips eSL-inside-dSL under `:cv_selector`
  (opt-in; LMTP classifiers stay `:invmse`).
- Stress notebook chunks for nested dSL, sequential factor LMTP, and
  factor-`A` mediation (via CausalMediation).

## [0.3.9] - 2026-08-18

### Added

- Sequential factor treatments: `SequentialPolicy` / `run_sequential_lmtp`
  accept `policies` (`DiscreteTreatmentPolicy` per time, or one policy
  broadcast). Dummy-coded Q, Díaz–Williams classification ratio at ``t = 1``.
  Mixed continuous/discrete `A_t` is rejected.
- `simulate_sequential_factor_mtp` (T=2 string `A_t`, recode `2 → 1`, sample
  g-computation oracle).

### Changed

- Categorical sequential treatments without `policies` still throw, and now
  point at `policies=` for multi-time recodes as well as `run_discrete_lmtp`
  for T=1.

## [0.3.8] - 2026-08-18

### Added

- Super Learner metalearners `:nnls` (R `method.NNLS`) and `:cv_selector`
  (Phillips discrete Super Learner / sl3 `Lrnr_cv_selector`; alias `:winner`).
- `family=:multinomial` Super Learner (simplex predictions; sl3-style mixture
  NLL / Brier stacking).
- Categorical-treatment LMTP: `DiscreteTreatmentPolicy`, `run_discrete_lmtp`,
  and `DiscreteInterventionalMean` using Díaz–Williams 2n classification
  density ratios with dummy-coded `A`. `handle_missing` matches `run_lmtp_grid`.
- Synthetics: `simulate_binomial_mtp`, `simulate_multinomial_outcome`,
  `simulate_categorical_treatment_mtp`.

### Changed

- `fit_super_learner` defaults to `:nnls` for gaussian outcomes and
  `:nnloglik` for binomial. `:discrete` is a deprecated alias of `:nnls`
  (becomes `:cv_selector` in 0.4).
- Under `family=:binomial`, `:glm` / `:glm_interact` / `:glm_quad` fit logistic
  models (R `SL.glm` family-aware behaviour).
- `execute_estimand` records `density_ratio=:classification` and engine
  `:discrete_lmtp` for discrete jobs. `plan_mtp` costs discrete A as a single
  contrast (`folds * 2` fits). Sequential LMTP rejects categorical treatments
  and points at `run_discrete_lmtp` for T=1.

## [0.3.7] - 2026-08-13

### Added

- Internal `CovariateSchema` (StatsModels `DummyCoding`) so string / categorical /
  `Bool` / numeric adjustment covariates encode to a fold-stable `Float64` design
  matrix without manual dummy coding. Wired through g-computation, LMTP (including
  fold cache), sequential and survival LMTP, and missing-data paths. Mediation
  façades are not yet on the fitted-schema path.
- Stress-validation notebook under `docs/stress/` (CDCS spine audit).
- `simulate_mixed_baseline_mtp` — linear MTP DGP with `String` / `Bool` baseline
  covariates (and rare `breed` level) for fold-stable `CovariateSchema` recovery;
  included in `run_julia_synthetic_once(:mixed_baseline_mtp)`.
- Contrast-learner guard: `validate_contrast_learners` rejects `:mean`-only
  libraries for g-comp / LMTP / sequential / survival.
- Sequential and survival LMTP accept `handle_missing` (including MAR terminal
  $S_T$ without complete-casing the outcome before IPCW).

### Changed

- `run_gcomp` bootstrap **refits** the outcome model on each resample
  (`n_boot = 0` → influence-function SE). Fixes under-coverage from ψ-only
  bootstrap ([#13](https://github.com/SimonAB/CausalTargeted.jl/issues/13)).
- IPCW weights from `handle_missing_data` enter LMTP / g-comp influence summaries
  ([#9](https://github.com/SimonAB/CausalTargeted.jl/issues/9)).

### Fixed

- `weighted_influence_summary` returns Hajek IF-scale centred IC and SE from that
  IC ([#15](https://github.com/SimonAB/CausalTargeted.jl/issues/15)).
- Survival LMTP applies censoring IPCW only in `Q`, not again at the summary
  step ([#16](https://github.com/SimonAB/CausalTargeted.jl/issues/16)).

## [0.3.6] - 2026-08-13

### Added

- Optional Super Learner trees via MLJ weakdeps: `:randomforest`
  (`MLJDecisionTreeInterface`) and `:xgboost` (`MLJXGBoostInterface`). Features
  are unscaled (intercept dropped only). `:randomforest` joins `RICH_SL_LEARNERS`;
  `:xgboost` stays explicit opt-in (rich library already has EvoTrees boosting).
  Neither enters `DEFAULT_SL_LEARNERS`, `SMALL_N_SL_LEARNERS`, or
  `adaptive_learners`.

## [0.3.5] - 2026-08-09

### Added

- Optional Makie MTP effect-curve plotting: `plot_mtp_curve`, `mtp_curve!`, and
  `CausalTargetedMakieExt` (load `CairoMakie` to activate). DataFrame defaults
  match `run_lmtp_grid` columns, including optional clamp strips and TE / NDE /
  NIE styling.
- Super Learner metalearner `:nnloglik` for `family=:binomial`: nonnegative
  Bernoulli log-likelihood fitting on trimmed candidate logits, with prediction
  rule `logistic(Σ wⱼ logit(pⱼ))` aligned to R `SuperLearner::method.NNloglik`
  (`dev/qc_nnloglik.R` for manual QC).

### Changed

- `[compat] MLJ` widened from `"0.20"` to `"0.20, 0.21, 0.22, 0.23"` so Super
  Learner weakdeps resolve against current MLJ (0.23.x). No API change; MLJFlow
  is unused.

## [0.3.4] - 2026-08-08

### Added

- Restore **CausalMediation** weakdep and `CausalTargetedCausalMediationExt` now
  that CausalMediation **0.1.0** is on General. Load with `using CausalMediation`
  to activate mediation façades (`run_mediation_grid`, and related).

## [0.3.1] - 2026-07-29

### Changed

- `:glmnet`, `:glmnet_lasso`, and `:glmnet_ridge` are Julia-native aliases over
  **MLJLinearModels** (via `CausalTargetedMLJExt`). Load with
  `using MLJ, MLJLinearModels`. The Fortran **GLMNet** weakdep / extension is removed.

## [0.3.0] - 2026-07-29

### Changed

- **EvoTrees** is a weakdep (`CausalTargetedEvoTreesExt`). Load with `using EvoTrees`.
  **MLJ** / **MLJLinearModels** are weakdeps for `:glmnet*` and `:mlj_*`.
- `DEFAULT_SL_LEARNERS` and `SMALL_N_SL_LEARNERS` are now `(:glm, :mean)` so
  default grids work without optional packages. Use `RICH_SL_LEARNERS` (and load
  MLJ/EvoTrees) for elastic-net / tree candidates.

## [0.2.3] - 2026-07-29

### Changed

- LMTP and mediation δ-grid jobs build typed `NamedTuple` rows (instead of
  `Dict{String,Any}`); simultaneous bands are applied on the result `DataFrame`.
  Public return type remains a `DataFrame` with the same column names.

## [0.2.2] - 2026-07-29

### Changed

- `OutcomeRegression` / `ExposureDensity` cache the full-sample covariate design
  `W`; predictions assemble treatment via `outcome_design_matrix` instead of
  rebuilding covariates from the `DataFrame` each time.
- Learner fit/predict dispatch uses `Val` methods behind Symbol façades
  (`_fit_learner` / `_predict_learner`).

### Added

- `covariate_design_matrix`, `outcome_design_matrix` helpers.

## [0.2.1] - 2026-07-29

### Changed

- `design_matrix`, `_expand_interactions`, and `_expand_quadratic` preallocate
  output matrices instead of building via `hcat` of temporary column vectors.

## [0.2.0] - 2026-07-29

### Changed

- `DEFAULT_SL_LEARNERS` is now `(:glm, :glmnet, :mean)` (leaner grids). Use
  `RICH_SL_LEARNERS` for interactions / EvoTrees (synthetic recovery defaults to rich).
- `fit_super_learner` returns typed `SuperLearnerFit`; fold caches store
  `Vector{SuperLearnerFit}` instead of `Vector{Any}`.
- **MLJ** / **MLJLinearModels** are weakdeps (`CausalTargetedMLJExt`); load with
  `using MLJ, MLJLinearModels`. **MLJFlux** extension now requires `MLJ` as well.
- Mediation grids honour `parallel=true` (default when `nthreads() > 1`), matching LMTP.
- Parallel δ-jobs use per-job `StableRNG` streams derived from the caller seed.
- Underscore-prefixed helpers are no longer exported (still available as
  `CausalTargeted._…` for debugging).
