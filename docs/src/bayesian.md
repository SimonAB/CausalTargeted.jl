# Bayesian Gaussian & hierarchical estimation

```@meta
CurrentModule = CausalTargeted
```

## Exact Bayesian Gaussian estimation

`fit_bayesian_gcomp` fits a Gaussian outcome regression with a declared
Normal–inverse-Gamma prior. Coefficients have a joint Student-t posterior after
integrating residual variance. The prior covariance of coefficients conditional
on residual variance is `sigma2 * covariance`; the constructor's `shape > 1`
restriction ensures finite marginal prior covariance. Scientific prior scales
are supplied explicitly and are never estimated from outcomes.
The conjugate parameterisation follows
[Murphy's Gaussian analysis](https://www.cs.ubc.ca/~murphyk/Papers/bayesGauss.pdf).

```julia
using CausalTargeted, DataFrames, LinearAlgebra
prior = ConjugateGaussianPrior(mean = zeros(3),
    covariance = 4.0 * Matrix{Float64}(I, 3, 3), shape = 3.0, scale = 2.0)
fit = fit_bayesian_gcomp(data, :Y, :A, [:W]; prior)
policy = smooth_bounded_logit_shift_policy(0.0, 1.0)
effect = bayesian_policy_contrast(fit, data, policy; deltas = [0.0, 0.2])
```

The default numeric design is intercept, treatment, then adjustment columns.
Categorical columns use the fitted schema. A custom fixed basis can include
interactions. The result describes `:policy_vs_observed`: the mean fitted
outcome under a policy minus that under the observed exposures on the supplied
target rows. Target rows, basis and policy constants are conditioned on.
For a `DiscreteTreatmentPolicy`, factual and assigned treatment levels must
occur in the fitting data; numeric levels follow the same support rule as
categorical levels. A target subset may omit a fitted level without removing
that level from the policy's available support.

The entire grid shares one coefficient posterior. Its covariance therefore
retains dependence between shifts, including legitimate rank deficiency. For
unknown variance use Student-t quantiles with `2 * shape` posterior degrees of
freedom. The Student-t scale matrix and covariance are different quantities.
These are model-based credible intervals, with no double-robustness claim.
Existing EIF inference and its eligibility checks remain separate.

### Missingness and adjustment

Missing outcomes require explicit Gaussian MAR handling. Fit the observed-data
likelihood; predictive draws of missing outcomes are separate from the posterior
of a mean effect. Missing treatment or adjustment values are unsupported.
Select `handle_missing=:mar` in the fit and request a draw separately with
`predictive_missing_outcomes(fit, data; rng)`. A custom fixed basis has signature
`(predictor_data, treatment_values) -> matrix`, retaining its column meanings.
With `observation_variance=...`, inference conditions on known residual variance
and the coefficient posterior is Gaussian rather than Student-t.

`graph_identification_status` records whether a matching certificate establishes
the query and actual adjustment set; without one it is `:user_assumed`.
`outcome_model_status` is always `:user_assumed`, for both default and custom
bases. A graph certificate does not establish regression adequacy. Interactions
do not themselves change the adjustment set. The conservative summary
`identification_status` stays `:user_assumed` for a supplied basis, while the
validated graph status and certificate remain available. Prior regularisation
can make rank-deficient models computable without demonstrating identification.

### Cross-fitted nuisance prediction

`BayesianGaussianLearner(; prior)` is an optional candidate in the existing
Super Learner. It fits each training fold separately and returns posterior mean
predictions. Its fitted state is distinct from a full-sample g-computation fit.
Coefficient covariance does not enter the existing EIF standard error.

### Validation

Independent analytic fixtures test posterior location, scale, covariance and
quantiles. The package `test/stress/bayesian_calibration.jl` script
separately reports prior-predictive calibration and fixed-parameter coverage,
with Monte Carlo uncertainty. Neither favourable simulation results nor a proper
prior guarantee validity under misspecification or poor overlap.

For one-level clustered models, Turing NUTS benchmarks confirm that structured
VI with `correction = :psis` closely tracks exact MCMC for clustered Gaussian
(``K = 30``, SD relative error `3.1%`, ``\hat{k} = 0.47``, scaling to
``K = 300`` in `< 1 s`) and clustered count models (Poisson ``K = 35``, SD
relative error `0.68%`, ``\hat{k} = 0.31``; Hurdle-NB2 warms in `~20 s` at
``K = 300, N = 4,527``). `correction = :psis` uses a built-in pure-Julia
Zhang–Stephens / [Vehtari et al. (2024)](https://jmlr.org/papers/v25/19-556.html)
smoother by default (`psis_backend = :builtin`). For the optional implementation
load `PSIS` and specify `psis_backend = :psisjl`. A different fitted tail can
move the same sample across the Pareto shape or effective sample size threshold.
Record `metadata.psis_diagnostics` with the analysis. This includes the backend,
version, tail rule, thresholds and reasons for withholding intervals. Hierarchical cluster models automatically encode categorical predictors
(`String`, `Symbol`, and `CategoricalValue`), `bayesian_policy_contrast` supports
`offset = :empirical` for target cohorts, and [`posterior_predictive`](@ref)
draws posterior-predictive replicates with observed-vs-predicted summaries for
`BayesianClusterHurdleFit` and `BayesianClusterGCompFit`. For a known site the intercept
is sampled conditional on the coefficient draw, preserving the fitted joint
covariance. A previously unseen site receives a fresh intercept shared by all
its observations in that draw. See
[Bayesian logistic estimation](bayesian_logistic.md) for clustered logistic PSIS
scaling limits at large ``K``.

### Pairwise arm contrasts, targeted policies, and trajectory rollouts

`bayesian_arm_contrasts` supports `pairwise = true` or explicit
`contrasts = [(a, b), ...]` alongside `reference`, returning joint posterior
covariance and directional probabilities (`prob_lt`, `prob_gt`). For in-silico
counterfactual rules, `bayesian_policy_contrast` also accepts
`multiplicative_shift_policy` and `dynamic_threshold_policy` (ranking or
thresholding units by a baseline score column). To roll fitted
`BayesianClusterGCompFit` or `BayesianClusterHurdleFit` transition models
forward across discrete post-intervention steps ``k = 0, \dots, T`` under
shared parameter and exogenous draws, call
`CausalDynamics.simulate_counterfactual_trajectories(fit, baseline_df, interventions; horizon, state_col, lag_col)`.

For these population simulations each site receives one new intercept per
component and draw, shared across visits and arms. Setting
`marginalize_random_effects=false` sets these intercepts to zero. Positive
Poisson and NB2 outcomes are sampled from their zero-truncated laws. Built-in
steps align innovations by visit, individual and mechanism. A custom callback
receives the same seed in each arm at each visit and controls alignment within
that visit. Compare arms from a single call using their shared
`context.draw_batch`. A repeated seed does not establish pairing between calls.
Prediction, arm contrasts and rollouts require converged fits.

### Irregular-panel cluster hazard, rebound, and bivariate heterogeneity

For sparse irregular-capture panels where fixed-session nonparametric survival
LMTP gates small follow-up cells, `fit_bayesian_cluster_hazard` fits a
`(1 | cluster)` complementary log-log (with ``\log(\Delta t_i)`` exposure
offset) or logistic discrete-time hazard. The logistic model requires
equal intervals and rejects an elapsed-time offset. Given a constant conditional
event probability ``p``, survival over ``t`` whole intervals is ``(1-p)^t``.
`bayesian_hazard_survival_contrast` averages that survival over site effects
after accumulating risk across visits. For complementary log-log fits the
horizon uses the time unit of the offset. `fit_bayesian_saturating_rebound` and
`bayesian_rebound_contrasts` model nonlinear saturating rebound kinetics
``\mu_a(t) = K_a (1 - e^{-k_a t})`` with analytical Woodbury cluster
marginalisation. For multi-trait studies testing coupled cluster heterogeneity
between two outcomes, `fit_bayesian_bivariate_cluster` fits joint
Gaussian+Gaussian (exact 2×2 Woodbury) or Gaussian+Poisson (exact closed-form
conditional Gaussian + Gauss–Hermite quadrature) hierarchical models and reports
posterior intervals and directional probabilities for ``\rho_{\text{cluster}}``
(and ``\rho_{\text{resid}}``).


Hazard and Gaussian–Poisson fits use approximate Gauss–Hermite integration.
Check sensitivity to `quadrature_order` (default 15), for instance by repeating
the fit at order 31. Inspect `metadata.grad_norm`, `metadata.hessian_min` and
`metadata.hessian_condition` before interpreting Laplace intervals.
Non-convergence or inadequate curvature prevents hazard and rebound summaries.
The bivariate fit then returns NaN summaries with
`metadata.intervals_available=false`.
