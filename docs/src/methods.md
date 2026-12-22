# Methods and literature

```@meta
CurrentModule = CausalTargeted
```

This page maps **CausalTargeted** APIs to the papers and books that define the
estimands, identification conditions, and estimators implemented in Julia.
Closest R companions include `lmtp` and `crumble`. Full bibliographic entries
(with DOIs) are in [References](references.md). Keys such as `diaz2023lmtp`
match `references.bib` in the CDCS book. Engine naming (`:lmtp` / `:mediation`,
not “crumble”) is summarised in
[NAMING.md](https://github.com/SimonAB/CausalTargeted.jl/blob/main/NAMING.md).

## Modified treatment policies and LMTP

The [continuous exposure tutorial](tutorial-policy.md) fits a point-treatment
shift and lets you compare the uncapped and capped weighting routes.

Gaussian Super Learner fits use normalised non-negative least squares on
out-of-fold candidate predictions. If normalising those coefficients produces
greater squared prediction loss than the best candidate, the package selects
that candidate instead. This predictive-risk guard extends ordinary normalised
NNLS; it does not establish nuisance consistency or confidence-interval coverage.

**Scientific problem.** Deterministic interventions that set a continuous exposure to a fixed
value are often scientifically uninteresting and exacerbate positivity violations. *Modified
treatment policies* (MTPs) shift or otherwise transform the *natural* value of treatment
(e.g. raise exposure by one standard deviation, subject to clamps).

| Topic | Primary sources | CausalTargeted surface |
|-------|-----------------|------------------------|
| Stochastic / population interventions | Díaz & van der Laan (2012), *Biometrics* ([doi](https://doi.org/10.1111/j.1541-0420.2011.01685.x)) | `ShiftPolicy`, additive / multiplicative / threshold policies |
| Bounded exponential-tilting stochastic interventions | Díaz & Hejazi (2020), *JRSS-B* ([doi](https://doi.org/10.1111/rssb.12362)); Schindl, Shen & Kennedy (2024) | `ExponentialTiltPolicy`, `exponential_tilt_policy`, `estimate_exponential_tilt`, `run_lmtp_grid(...; policy)` |
| Longitudinal MTPs (LMTP): ID, EIF, TMLE & sequential DR | Díaz, Williams, Hoffman & Schenck (2023), *JASA* ([doi](https://doi.org/10.1080/01621459.2021.1955691)) | `run_lmtp_grid`, `lmtp_tmle_contrast`, `LongitudinalPolicy` |
| Point treatment, repeated outcomes (joint ``Σ``) | Rosenblum & van der Laan (2010), *IJB* ([doi](https://doi.org/10.2202/1557-4679.1238)) | `run_repeated_outcome_msm`, `msm_contrast` |
| Parametric treatment×time MSM | Rosenblum & van der Laan (2010), *IJB* ([doi](https://doi.org/10.2202/1557-4679.1238)) | `run_parametric_repeated_msm`, `ParametricRepeatedOutcomeMSM` |
| Software companion (R) | Williams & Díaz (2023), *Observational Studies* ([link](https://muse.jhu.edu/article/883479)) | `lmtp` companion; Julia APIs differ |
| Discrete-time survival / event-time LMTP | Díaz, Hoffman & Hejazi (2024), *Lifetime Data Analysis* ([doi](https://doi.org/10.1007/s10985-023-09606-7)) | `SurvivalPolicy`, `CompetingRiskSurvivalPolicy`, `run_survival_lmtp` |

**Point-treatment continuous MTP.** `run_lmtp_grid` estimates a δ-indexed curve under a
user-chosen `ShiftPolicy`, with cross-fitted outcome and treatment nuisances and optional
TMLE fluctuation. Density-ratio options (`gaussian`, classification, hybrid) implement
practical continuous-exposure clever covariates in the spirit of the LMTP literature.

### Targeting and uncertainty contract

For eligible untruncated LMTP fits, the TMLE path targets each policy arm with its own weighted intercept
submodel. For Gaussian outcomes, the arm-specific shift solves
``\sum_i H_{d,i}(Y_i-Q_{obs,i}-\epsilon_d)=0``; binomial and count outcomes use the corresponding weighted
logit-intercept or log-link scale score. The fitted intercept is applied to both the factual offset and the
counterfactual prediction. The final arm score is
``D_d=Q_d^*+H_d(Y-Q_{obs,d}^*)`` and the contrast influence curve is
``(D_1-D_0)-\mathbb{P}_n(D_1-D_0)``. The `:eif` one-step path uses the initial regressions and the same full
clever-covariate correction without targeting.

Finite classifier or clever-covariate caps leave point estimation available, but ordinary EIF uncertainty is
unavailable: the result carries `inference_status=:truncated_weights` and `NaN` standard errors, limits, and
influence contributions. The uncertainty gate itself leaves an already-computed point result unchanged; changes
to targeting or nuisance-cache correctness can still change point estimates across releases.
`weight_truncation=false` opts into the uncapped route for supported finite-support discrete
policies and unclamped, constant additive Gaussian shifts. Machine-epsilon guards protect the ratio arithmetic;
guards inside a selected learner remain in force. Clamped continuous policies, nonconstant shifts, unsupported
missingness or covariate-imputation paths, and failed positivity checks remain gated. A targeting weight below
one reports `:attenuated_targeting`; attenuation does not restore the ordinary regular EIF contract.

The identifying DAG for the linear synthetic DGP (`simulate_linear_mtp`) is baseline
confounding of a continuous exposure:

```@example methods-lmtp
using CausalDynamics, DAGMakie, CairoMakie
nothing # hide
```

```@example methods-lmtp
g = @dag begin
    W → A
    W → Y
    A → Y
    exposure = A
    outcome = Y
end
id = identify(g, TotalEffectQuery(:A, :Y))
fig = dagfigure_backdoor(g; label_position = :inner)
fig
```

**Sequential / multi-time LMTP.** `SequentialPolicy` / `run_sequential_lmtp` implement a
practical recursive outcome regression with a TMLE-style correction at ``t = 1``, following the
sequential identification strategy of Díaz et al. (2023). Numeric `A_t` share an additive
`ShiftPolicy`. Categorical `A_t` take per-time `DiscreteTreatmentPolicy` values in `policies`
(dummy-coded outcome regressions and classifier-based ratios). Mixed continuous
and categorical treatments take one policy per occasion, with Gaussian ratios
for continuous occasions. Pair with CausalDynamics
`TemporalEffectQuery` + `unroll_temporal_dag` → `identify`, then
`sequential_spec_from_identification` / `plan_sequential` (or
`sequential_identification_certificate`) so estimation carries an explicit ID certificate.
`estimand_from_query` on a `TemporalEffectQuery` still builds a numeric
`LongitudinalPolicy` by default; pass nonempty `policies` and wide `treatments`
(`:A1`, `:A2`, …) for a factor `SequentialPolicy`.
Observational panels from CausalDynamics `simulate_panel` use the same wide layout
(`baseline` / timed `:a1`,`:a2` / terminal `:y`) that `SequentialPolicy` expects;
`execute_estimand` merges the certificate before running sequential LMTP.
Latent/filter outputs enter via CausalDynamics `ObservationBridge` /
`panel_from_latent_series` before the same sequential path.

**Checking uncertainty after successive shifts.** For continuous treatments,
compare each shift with the conditional treatment SD given the preceding
history. A modest shift at each visit can still concentrate most of the
weight on a few subjects. The effective sample size in each entry of
`ratio_diagnostics` uses the ratio for that visit alone. To check cumulative
overlap across all visits ``W_i^{\mathrm{cum}} = \prod_{t=1}^T r_{i,t}``,
inspect `fit.cumulative_weight_diagnostics`, which exposes `ess`,
`ess_fraction`, `max_weight`, `max_squared_weight_share`, `concentrated`, and
`warning_reason` directly from `fit.ratios`:

```julia
weights = reduce((a, b) -> a .* b, fit.ratios)
ess_fraction = sum(weights)^2 / (length(weights) * sum(abs2, weights))
max_squared_weight_share = maximum(abs2, weights) / sum(abs2, weights)
```

`cumulative_weight_diagnostics.concentrated` is set to `true` (with an
explanatory `warning_reason`) whenever `ess_fraction < 0.25` or
`max_squared_weight_share > 0.25`. Even when variance ratios appear near ``1``,
cumulative ``\mathrm{ESS}/n < 0.2`` can still produce severe upper-tail interval
misses. This flag describes weight concentration; no universal threshold
guarantees coverage. Check both tails of the interval under simulated
histories representative of the intended application. A few extreme
estimates can dominate both the empirical variance and the mean reported
variance, even when many intervals miss the target on the same side.

With a binary endpoint the one-step estimate can fall outside the unit
interval. `inference_status = :available` indicates that the package
computed inference under the specified policy. It gives no assurance of
finite-sample calibration. For `run_survival_lmtp`, the result additionally
exposes `out_of_range_estimate` (`!(0.0 < estimate < 1.0)`) and `interval_scale`
(`:logit` for interior risks with positive SE, `:linear_clipped` when falling
back to linear Wald bounds clipped to ``[0, 1]`` outside ``(0, 1)`` or at
`se == 0`, and `:unavailable` when interval inference is withheld). When an
available survival or competing-risks estimate falls outside ``(0, 1)``,
`run_survival_lmtp` logs a warning noting that transformed logit intervals are
unavailable and linear clipped bounds were used. Clipping an estimate into
range before applying a logit transformation hides the excursion. Report how
often the transformation is undefined and compare intervals on the same fits.

Intervals
are withheld (`NaN` SE and confidence limits) whenever quantile clamping
applies (`inference_status = :unsupported_continuous_policy`) or weight
truncation is active (`inference_status = :truncated_weights`), while failed
positivity checks take precedence (`:positivity_violation`).

**Discrete-time survival / event-time LMTP.** `SurvivalPolicy` / `run_survival_lmtp`
estimate event-free probability at a horizon under a continuous shift or discrete
recode on time-ordered treatments. Use `CompetingRiskSurvivalPolicy` for primary
event cumulative incidence in the presence of a competing event. Both paths
use at-risk sequential regression and can estimate time-varying right-censoring
probabilities. Pair event-free survival with CausalDynamics `TemporalEffectQuery`
and `survival_identification_certificate`. See the [event-time tutorial](tutorial-event-time.md)
for the distinction between competing events and censoring and the conditions for
score-based uncertainty.

**Repeated outcomes under a static treatment.** When treatment is fixed once and
the same response is measured at several times (wide `Y1…YT`),
`run_repeated_outcome_msm` estimates the unstructured profile
``τ(t)=E[Y_t\mid do(A=1)]-E[Y_t\mid do(A=0)]`` with a **joint** influence-function
covariance. Shared cross-fit propensity and per-time outcome regressions yield
``\widehat\Sigma`` so contrasts such as ``τ(t_3)-τ(t_2)`` use
`msm_contrast`. Default `estimator=:tmle` fluctuates ``Q_t`` on the
shared clever covariate ``A/g-(1-A)/(1-g)``; `:eif` is the untargeted one-step.
Long `(id, time, Y)` tables pivot with `unstack_repeated_outcomes`.
Missingness is a complete-profile policy (`time_indexed=true`); ``Y_t`` are
never imputed. This is the point-treatment / multi-outcome setting
(Rosenblum & van der Laan 2010; R `tmle::tmleMSM` as a conceptual reference),
not sequential LMTP (time-varying ``A_t``). Pair with
`identify_repeated_outcomes` (CausalTargeted helper over CausalDynamics
`TotalEffectQuery`) when each ``Y_t`` shares a backdoor set.
Parametric MSMs project that profile (or stacked means ``μ(t,a)``) onto a
design with GLS: `run_parametric_repeated_msm` / `ParametricRepeatedOutcomeMSM`
(`:constant`, `:linear_time`, `:factor_time`, custom matrices, or
`:mean_treatment_time` with `target=:mean`). Pass `cluster=:cluster` (or a
length-`n` id vector) for a **cluster-robust** sandwich on ``\widehat{\Sigma}``;
point estimates are unchanged (sampling hierarchy, not BLUP). Synthetic gates:
`simulate_repeated_outcome_ate`, `simulate_mean_treatment_time_msm`. Generative
nested ``U`` DGPs live in CausalDynamics (`RandomEffectSpec`).

**Gaussian MMRM (optional MixedModels extension).** For a **static** treatment
and repeated Gaussian outcomes in long `(id, time, Y)` form, `fit_mmrm` /
`run_mmrm` fit `outcome ~ treatment * time + baseline + (1 | id)` (default) or
an `:unstructured` random-effects approximation `(1 + visit | id)` with an
internal categorical visit factor. `mixed_g_computation` supplies
visit-specific contrasts through the common parametric standardisation layer
(default `random_effects=:zero`). Each visit is standardised over its *observed
rows*: with unbalanced follow-up, visit means may represent different empirical
populations and use row weights rather than equal subject or cluster weights.
This is a **parametric trial-style reference** beside LMTP/MSM, not a substitute
for discrete longitudinal LMTP. The covariance choice in `fit_mmrm` describes
the fitted random-effects structure; it is separate from g-computation's
coefficient uncertainty. Requires the optional extension dependencies. Stress:
[`docs/stress/mmrm_stress.qmd`](https://github.com/SimonAB/CausalTargeted.jl/blob/main/docs/stress/mmrm_stress.qmd).

**Transport weights.** `domain_transport_weights` and `transport_weighted_mean`
provide marginal domain reweighting. `run_transport_dr` estimates the target
ATE with covariate-conditional outcome and weighting models. See the
[study-design tutorial](tutorial-designs.md) for assumptions and an executable
synthetic transport example. [Dahabreh et al. (2020)](https://doi.org/10.1002/sim.8426)

**Decision.** `choose_policy` evaluates labelled `Estimand`s with
`execute_estimand` and returns a `PolicyChoice` (max/min scalar TE).

## Targeted learning, Super Learner, and cross-fitting

Adjustment covariates are encoded before they enter Super Learner. An internal
fitted schema uses StatsModels default `DummyCoding` for string and categorical
columns and preserves its levels, dummy-column meanings, and column order across
all folds. Numeric values (including ordinary integer columns) remain one
continuous column, while `Bool` becomes numeric 0/1. Missing-data handling
(`:drop`, `:impute`, `:ipcw`, or `:ipcw_impute`) occurs before schema fitting;
the schema itself does not impute or standardise.

Finite-support treatments use `DiscreteTreatmentPolicy`: T=1 via
`run_discrete_lmtp`, multi-time via `SequentialPolicy` `policies`. Integer
columns remain numeric on the continuous MTP path unless factorised. Random
Forest, EvoTrees, and XGBoost receive numeric dummy columns rather than native
categorical features; Random Forest therefore computes `mtry` from the encoded
feature count.

**Missing data.** Full policy catalogue: [Missingness](missingness.md).
In brief: incompleteness is stratum × PCH rung (Structural ``R`` in
CausalDynamics; Dynamical sequential / survival gaps; Observable policies
here). `handle_missing_data` supports `:drop`, `:impute`, `:ipcw`, and
`:ipcw_impute` before schema fitting; IPCW weights enter IF summaries so
`:drop` and `:ipcw` need not coincide. Survival censoring IPCW is not MAR
missing ``S_T``. Opt-in `impute_posterior` + `run_lmtp_grid(...; imputation=)`
pools under a MAR certificate. Stress: [missingness grid stress](stress_validation.md#Missingness-grid-stress).

**G-computation SEs.** `run_gcomp` percentile intervals use a **refitting**
bootstrap (redraw rows, recompute cross-fitted ``Q``). Missing-data strategies
also refit their response weights and covariate preprocessing on each resample
of the original rows; `bootstrap_refits_missingness` records this behaviour.
With `estimator=:plugin`,
`n_boot=0` returns the point estimate and unavailable inferential SE/limits
(`NaN`). Its `prediction_se` measures fitted-contrast variation only.
For a complete-data binary ATE with independent rows, `estimator=:onestep`
adds the cross-fitted AIPW correction and uses the matching influence curve.
It requires one outcome fit and, unless `propensity` is known, one propensity
fit per fold, using the package's usual cross-validated binomial stack rather
than inverse training-MSE weighting. A known scalar or
row-aligned probability vector can describe randomised treatment assignment.
Both avoid hundreds of bootstrap outcome-model refits.
This is a distinct estimator; it does not silently replace plug-in g-computation.

**Covariance and sampling units.** Discrete static contrasts share outcome fits
and calculate variance from paired influence contributions. Cluster IDs remain
aligned after missingness handling; IPCW weighting precedes cluster aggregation.
Cluster-aware folds keep dependent rows together. Bootstrap cluster copies receive
distinct covariance IDs while copies of the same original sampling unit remain in
one validation fold; unsuccessful replicates are counted. A result with too few
successful draws has `status=:insufficient_success` and unavailable limits,
rather than a substituted point-fit interval. Staggered DiD aggregation retains
shared-control and repeated-unit covariance. Cell-only external tables without
unit influence contributions report `se=NaN` and `covariance_status=:unavailable`;
the former independence approximation is retained separately as
`independence_se` and is not presented as the contrast's inferential SE.

**Policy regularity.** A hard clamp maps ranges of a continuous exposure onto
boundary points, creating atoms; ordinary nonparametric EIF intervals are
therefore unavailable for nonzero shifts. The default `run_lmtp_grid` warns and
returns point estimates with `inference_status=:unsupported_clamped_policy`
and `NaN` limits. For a regular smooth alternative, construct
`policy = smooth_bounded_logit_shift_policy(L, U)` with prespecified finite
bounds and run `run_lmtp_grid(...; policy, weight_truncation=false,
density_ratio=:gaussian)`. Its `δ` is an additive shift on
`logit((A-L)/(U-L))`; this is a different estimand from the additive raw-scale
policy. The transform is smooth and invertible for exposures strictly inside
`(L,U)`. The uncapped EIF route still requires conditional overlap, correctly
specified or sufficiently accurate nuisance fits, and suitable moments; these
conditions do not guarantee nominal small-sample coverage. See
[Díaz et al. (2023)](https://doi.org/10.1080/01621459.2021.1955691) for the
regularity conditions for continuous-exposure longitudinal MTPs.

**Bounded exponential-tilting stochastic interventions.** When covariate-conditional
overlap is weak, deterministic shifts can suffer from severe density-ratio variance.
`exponential_tilt_policy(; bound = M, center = c)` instead defines an exponential-tilting
stochastic intervention ``g_\delta(a \mid W) \propto \exp(\delta \phi(a)) g(a \mid W)``
following Díaz & Hejazi (2020) and Schindl, Shen & Kennedy (2024), with smooth bounded
score ``\phi(a) = M \tanh((a - c) / M)`` (or linear ``\phi(a) = a - c`` when
`bound = nothing`). When `bound = M > 0`, the true density ratio satisfies
``\exp(-2|\delta|M) \le H_\delta(A, W) \le \exp(2|\delta|M)`` almost surely with zero
ad-hoc weight truncation. `estimate_exponential_tilt` (and `run_lmtp_grid` with
`policy = exponential_tilt_policy(...)`) fits ``\log m_0(W)`` by strictly convex
calibration balancing, targets cross-fitted canonical-link outcome regressions
``\hat{\theta}_\delta(W)`` via weighted-intercept TMLE, and reports dual-axis EIF
inference for both the outcome contrast ``\tau(\delta)`` and the realised mean exposure
shift ``\Delta(\delta)``, alongside studentised multiplier bootstrap intervals
(`studentised_multiplier_ci`).

Finite ratio caps also gate inferential output; `weight_truncation=false` is
restricted to documented regular policy classes. No small-*n* default selects
a cap by minimising the empirical variance alone.
The multiplier helper centres columns internally, but resampling cannot repair a
biased or incomplete score. Continuous point-intervention contrasts return
unavailable inferential SEs. Sequential and survival LMTP use cumulative
density-ratio one-step scores. The continuous, mixed and survival runners
report whether the policy and weight configuration support ordinary
score-based uncertainty through `inference_status`. See the
[event-time tutorial](tutorial-event-time.md) and the relevant docstrings.
Mean-imputed covariates and missingness indicators are preprocessing, rather
than a general causal recovery method. Grid fits that actually impute covariates
retain point estimates but report `:unsupported_covariate_imputation` and
unavailable inferential limits; this is distinct from posterior draws for
missing outcomes under a declared Gaussian MAR model.

This fitted-schema path covers CausalTargeted's g-computation, LMTP Gaussian and
classification/hybrid density-ratio nuisances, fold caching, sequential LMTP,
survival LMTP, and missing-data nuisance models. CausalMediation reuses
`fit_covariate_schema` / `design_matrix` for fold-stable string and categorical
covariates when running `run_mediation_grid`.

**Parametric regression standardisation.** `fit_parametric_gcomp` fits an
outcome model; `gcomp_mean`, `gcomp_contrast`, and `gcomp_interaction` select
target rows, apply interventions to copies, predict on the response scale, and
average over those rows. The default `backend=:glm` retains Gaussian/identity,
binomial/logit, Gamma/log, and fixed or estimated NB2/log fits. The optional
`backend=:mixed` uses supported Gaussian LMM and fixed- or estimated-shape
NB2 random-intercept fits. `run_parametric_gcomp` fits and contrasts in one call.
These are parametric references separate from cross-fitted `run_gcomp` and LMTP.

Training and target tables may have different rows, sizes, and order. The target
need not contain an outcome column. Target selection precedes intervention;
`gcomp_interaction` compares treatment effects *within the observed modifier
subgroups*. Each selected target predictor must be complete-case, without
silent row dropping or imputation. Interventions rebuild the fitted formula
schema, including categorical contrasts, transformations, and interactions;
unseen fixed-effect levels are rejected. Mixed grouping identifiers cannot be
intervened on. A grouping factor such as site need not be a treatment-assignment
unit: treatment may vary between individuals within a site. The static-treatment
restriction remains in the repeated-outcome convenience interfaces.

For mixed predictions, `random_effects=:zero` sets latent effects to zero;
`:marginal` integrates the response mean over the supported fitted Gaussian
random-effects distribution. These agree for Gaussian identity-link models,
including supported random coefficients. For NB2/log random-intercept models,
`:marginal` multiplies `exp(Xβ)` by `exp(σ_b²/2)`. It does not average fitted
subject-specific effects. State the mode explicitly for new nonlinear mixed
calls. GLM inference keeps `covariance=:hc3` by default, with `:model` and
`:none` available; mixed fixed-effect delta inference uses the fitted
fixed-effect covariance. Ratios use log-scale intervals and multiple effects
use their joint coefficient covariance. Delta inference holds fitted shape,
dispersion, and variance components fixed. Marginalising predictions does not
propagate their estimation uncertainty. The existing estimated-shape NB2
`mixed_g_computation` parametric bootstrap refits the hierarchical model;
`bootstrap_gcomp_interaction` remains the GLM row-refit bootstrap. Unsupported
mixed bootstrap requests fail explicitly. These procedures do not alter the
cross-fitted inference of `run_gcomp`.

| Outcome backend | Fitting | Prediction modes | G-computation uncertainty |
|:--|:--|:--|:--|
| GLM Gaussian, binomial, Gamma | Formula fit | Response scale | HC3, model, none; GLM interaction row bootstrap |
| GLM NB2, fixed or estimated shape | Formula fit | Response scale | HC3/model/none conditional on shape; refit interaction bootstrap |
| Gaussian LMM | Optional `backend=:mixed` or fitted-model adapter | `:zero`, `:marginal` (same mean under identity link) | Fixed-effect model delta covariance; variance components held fixed |
| NB2/log mixed, fixed shape | Optional `backend=:mixed` or fitted-model adapter; supported random intercept | `:zero`, `:marginal` | Fixed-effect model delta covariance; shape and variance held fixed |
| NB2/log mixed, estimated shape | Dedicated `fit_profiled_nb2`, optional `backend=:mixed`, or fitted-model adapter | `:zero`, `:marginal` | Fixed-effect delta; legacy trajectory parametric bootstrap refits shape and variance |

The same GLM workflow remains valid:

```julia
using CausalTargeted, DataFrames, StatsModels
training = DataFrame(Y=[1.0, 2.0, 2.5, 3.5, 1.3, 2.2],
                     A=[0, 1, 0, 1, 0, 1], X=[0.0, 0.0, 1.0, 1.0, 2.0, 2.0])
fit = fit_parametric_gcomp(@formula(Y ~ A + X), training; family=:gaussian)
gcomp_contrast(fit, select(training, Not(:Y)); treatment=:A,
               reference=0, comparison=1)
```

For a non-longitudinal mixed model, individuals can have different treatments
within a site. Load the optional extension stack before fitting:

```julia
using CausalTargeted, MixedModels, FastGaussQuadrature, NLopt, SpecialFunctions
using DataFrames, StatsModels, Random, Distributions
rng = MersenneTwister(30)
training = DataFrame(site=repeat(1:16, inner=6),
                     A=repeat([0.0, 1.0, 0.0, 1.0, 0.0, 1.0], 16),
                     Group=repeat(["low", "high"], inner=3, outer=16),
                     X=randn(rng, 96))
site_effect = 0.4 .* randn(rng, 16)
training.Y = 1 .+ 0.6 .* training.A .+ 0.3 .* training.X .+
             0.2 .* (training.Group .== "high") .+
             site_effect[training.site] .+ 0.1 .* randn(rng, 96)
fit = fit_parametric_gcomp(@formula(Y ~ A * Group + X + (1 | site)), training;
                           backend=:mixed, family=:gaussian, id=:site)
target = select(training, Not(:Y))
gcomp_contrast(fit, target; treatment=:A, reference=0.0,
               comparison=1.0, random_effects=:zero)
gcomp_interaction(fit, target; treatment=:A, reference=0.0,
                  comparison=1.0, modifier=:Group,
                  modifier_reference="low", modifier_comparison="high",
                  random_effects=:zero)
```

For an NB2/log mixed random-intercept model, the two modes have different
means. `theta` supplies a fixed shape; omitting it selects the dedicated
estimated-shape fitter:

```julia
μ = exp.(0.2 .+ 0.4 .* training.A .+ 0.1 .* training.X .+
         site_effect[training.site])
training.Count = [rand(rng, NegativeBinomial(2.0, 2.0/(2.0+m))) for m in μ]
nbfit = fit_parametric_gcomp(@formula(Count ~ A + X + (1 | site)), training;
                             backend=:mixed, family=:negbin, theta=2.0, id=:site)
gcomp_contrast(nbfit, select(training, Not(:Count)); treatment=:A,
               reference=0.0, comparison=1.0, scale=:ratio,
               random_effects=:marginal)
```

The trial-style repeated-outcome front end remains available. Here `arm` is
static within each `subject`; each observed visit contributes its actual rows:

```julia
panel = DataFrame(subject=repeat(1:24, inner=3), visit=repeat(0:2, 24),
                  arm=repeat(Float64.(isodd.(1:24)), inner=3),
                  W=repeat(randn(rng, 24), inner=3))
panel.Y = 1 .+ 0.5 .* panel.arm .+ 0.2 .* panel.visit .+
          0.1 .* panel.W .+ 0.3 .* randn(rng, 72)
run_mmrm(panel; outcome=:Y, treatment=:arm, time=:visit,
         id=:subject, baseline=[:W], random_effects=:zero)
```

Neither random effects nor parametric fitting identify a causal effect by
themselves. Interpretation still requires an appropriate treatment and target
population definition, exchangeability, positivity, consistency, and a suitable
outcome model.

| Topic | Primary sources | CausalTargeted surface |
|-------|-----------------|------------------------|
| TMLE | van der Laan & Rubin (2006); van der Laan & Rose (2011, 2018) | `estimator=:tmle`, fluctuation helpers |
| Super Learner | van der Laan, Polley & Hubbard (2007); Phillips et al. (2023) | `fit_super_learner`; metalearners `:nnls`, `:nnloglik`, `:cv_selector` (dSL), `:invmse`; `family=:multinomial` (sl3-style simplex) |
| Optional MLJ linear nuisances | MLJ / MLJLinearModels (weakdep) | `:mlj_ridge`, `:mlj_lasso`, `:mlj_elasticnet`, `:mlj_logistic` after `using MLJ, MLJLinearModels` (features standardised; never in small-*n* presets) |
| Optional Random Forest nuisance | MLJ / MLJDecisionTreeInterface (DecisionTree.jl weakdep) | `:randomforest` after `using MLJ, MLJDecisionTreeInterface` (unscaled features; regression or probabilistic classification) |
| Optional XGBoost nuisance | MLJ / MLJXGBoostInterface (XGBoost.jl weakdep) | `:xgboost` after `using MLJ, MLJXGBoostInterface` (unscaled features; regression or probabilistic classification) |
| Optional neural nuisances | MLJFlux (Flux) | `:mlj_mlp`, `:mlj_nn_binary` after `using MLJFlux` — never in small-*n* presets |
| Cross-fitting / sample splitting | Zheng & van der Laan (2011); Chernozhukov et al. (2018) | `crossfit_indices`, fold caches |
| Applied TMLE overview | Schuler & Rose (2017) | Pedagogical pointer |

At **small *n***, rich libraries overfit. `recommend_run_options` / `adaptive_learners`
prefer lean GLM/mean stacks when `n < 80`, consistent with the Super Learner principle that
the library must be *estimable* at the sample size at hand. For binary propensity or outcome
nuisances where probability calibration matters, `fit_super_learner(...; family=:binomial)`
defaults to `:nnloglik` (R `method.NNloglik`). The discrete Super Learner is
`metalearner=:cv_selector` (Phillips dSL / sl3 `Lrnr_cv_selector`). Pass a
`nested_sl_candidate` in the library to nest an ensemble Super Learner inside
that selector (eSL-inside-dSL; opt-in, not a new default). LMTP density-ratio
classifiers stay on `:invmse`. Categorical
outcomes use `family=:multinomial` (convex combination of class-probability
matrices; sl3 `loss_loglik_multinomial`). Categorical *treatments* in LMTP use
`run_discrete_lmtp` with Díaz–Williams classification density ratios, not a
multinomial propensity. Arm contrasts (e.g. SS vs R) can use
`run_discrete_lmtp_contrast`, which fits two static policies and differences
the estimates (independent SE approximation). For binary presence outcomes
(`Y ∈ {0,1}`), pass `family_outcome = :binomial` so outcome nuisances use
logistic Super Learner fits rather than the default Gaussian location model:

```julia
run_discrete_lmtp_contrast(
    df, :arm, :infected;
    arm_hi = "SS", arm_ref = "R", levels = ["R", "SS", "SC"],
    baseline = [:weight],
    family_outcome = :binomial,
    learners_outcome = (:glm, :mean),
)
```

For nonnegative count outcomes (parasite totals, colony counts), use
`family_outcome = :poisson` or `:negbin`. Nuisance models use log-link GLMs;
profiled NB shape per cross-fit fold; TMLE targeting uses a log-link fluctuation
on the fitted mean. The reported estimand is ``E[Y \mid \mathrm{do}(A)]`` on
the count scale ([#36](https://github.com/SimonAB/CausalTargeted.jl/issues/36)):

```julia
run_discrete_lmtp_contrast(
    df, :arm, :count;
    arm_hi = 1, arm_ref = 0, levels = [0, 1],
    baseline = [:weight],
    family_outcome = :negbin,
    learners_outcome = (:glm_nb, :mean),
)
```

When excess zeros are scientifically co-primary, prefer the two-part hurdle
path below rather than a single count model.

The same `family_outcome` keyword is forwarded by `run_lmtp_grid` and
`run_discrete_lmtp`. Multi-time factor recodes use the same policies on
`run_sequential_lmtp`. Optional MLJ / MLP candidates are
**opt-in**: they can improve recovery on some DGPs in a single synthetic draw while diluting
others (overfitting vs generalisation). Prefer repeated Monte Carlo and library ablations before
changing defaults.

## Panel bridge (CausalDynamics → CausalTargeted)

CausalDynamics provides the temporal identification certificate, maps the
variables in the query to panel columns, and checks empirical support when
data are supplied. [`plan_targeted_estimation`](@ref) (and
[`plan_session_estimation`](@ref) for single-session slices) uses those
inputs to select an estimator and outcome family and returns an
[`EstimationPlan`](@ref). [`run_estimation_plan`](@ref) executes
discrete and hurdle plans.

The runner refuses queries that the certificate does not identify by default.
With `on_unidentified = :exploratory`, a descriptive result carries
`identification_status = :not_identified_by_procedure`. A structural skip is
refused in either mode. Complete-case support counts describe the available
analysis rows. A time-indexed missingness certificate is carried through the
plan as `capture_conditioned`.

| `plan.engine` | Runner | Notes |
|---------------|--------|-------|
| `:discrete_lmtp` | `run_estimation_plan(...; arm_hi, arm_ref, levels)` | Same-occasion arm contrast; default for static grid designs |
| `:two_part_discrete_lmtp` | `run_estimation_plan(...; arm_hi, arm_ref, levels)` | Uses `plan.presence_col` / `plan.intensity_col` from `OutcomeKind.hurdle` |
| `:sequential_lmtp` | `sequential_spec_from_identification` + `run_sequential_lmtp` | Not wrapped by `run_estimation_plan` |
| `:lmtp_grid` | `run_lmtp_grid` | Continuous shift LMTP; pass `lower_q` / `upper_q`, not `shift` |

```julia
using CausalDynamics, CausalTargeted, DataFrames

spec = TemporalDAGSpec(
    nodes = [
        TemporalNodeSpec(
            :grid_type;
            temporal_support = FromOnsetSupport(0),
            value_representation = :attribute,
            causal_role = :assigned,
        ),
        TemporalNodeSpec(:fec; value_representation = :state),
    ],
    edges = [LaggedEdge(:grid_type, :fec, 0)],
)
u = unroll_temporal_dag(spec, 4)
query = TemporalEffectQuery(:grid_type, :fec, 2, 2)
plan = CausalTargeted.plan_targeted_estimation(
    u, query, propertynames(wide);
    data = wide,              # optional: sets plan.estimability
    outcome_specs = Dict(     # optional: hurdle → :two_part_discrete_lmtp
        :fec => NodeOutcomeSpec(OutcomeKind.hurdle, :fec_bin, :fec_intensity),
    ),
)
res = run_estimation_plan(
    wide, plan;
    arm_hi = "SS", arm_ref = "R", levels = ["R", "SS", "SC"],
    learners_outcome = recommend_run_options(nrow(wide)).learners_outcome,
)
```

For queries on the same variable at a later time, the planner selects
`:sequential_lmtp`. For continuous shift plans, see [`run_lmtp_grid`](@ref)
for the grid bounds `lower_q` and `upper_q`. Supply shifts with
`deltas`. The [stress notebook](https://github.com/SimonAB/CausalTargeted.jl/blob/main/docs/stress/apodemus_panel_stress.qmd) uses
private cohort data supplied locally.

### Super Learner candidate roles

- `:glm`, `:glm_interact`, and `:glm_quad` provide ordinary, interaction-expanded,
  and quadratic-expanded GLMs (logistic under `family=:binomial`).
- `:glmnet` and its lasso/ridge aliases provide regularised linear candidates
  through MLJLinearModels.
- `:randomforest` provides a bagged Random Forest through MLJ and DecisionTree.jl.
  Its conservative defaults support stable nuisance estimation at modest sample sizes.
- `:evotree` and `:evotree_deep` provide Julia gradient boosting through EvoTrees.jl.
- `:xgboost` provides gradient boosting through MLJ and XGBoost.jl.
- `:mlj_mlp` and `:mlj_nn_binary` provide optional MLJFlux neural candidates.
- `:mean` is the intercept-only reference and fallback learner. It is **not** a
  standalone treatment-contrast engine: `run_gcomp`, `run_lmtp_grid`, and related
  entry points reject `learners=(:mean,)` with an `ArgumentError`. Always pair
  `:mean` with at least one treatment-dependent candidate (typically `:glm`).

The base `DEFAULT_SL_LEARNERS` remains `(:glm, :mean)`. `RICH_SL_LEARNERS`
adds `:randomforest` for bagging/model-class diversity, while `:xgboost` remains
explicit opt-in because the rich library already contains EvoTrees boosting.
`SMALL_N_SL_LEARNERS` and `adaptive_learners` remain conservative and do not add
either flexible tree learner automatically.

```julia
using CausalTargeted, MLJ, MLJLinearModels
using MLJDecisionTreeInterface, MLJXGBoostInterface

fit = fit_super_learner(
    X,
    y;
    learners = (:glm, :glmnet, :randomforest, :xgboost, :mean),
)
```

Current Random Forest configuration:

| MLJ parameter or behaviour | Value |
|---|---:|
| `n_trees` | 500 |
| `n_subfeatures` | computed at fit time as `max(1, floor(sqrt(number of predictors)))` |
| `min_samples_leaf` | 5 |
| bootstrap sampling | enabled |
| `sampling_fraction` | 1.0 |
| `rng` | `MersenneTwister(42)` |

Current XGBoost defaults:

| MLJ parameter | Default |
|---|---:|
| `num_round` | 100 |
| `max_depth` | 2 |
| `eta` | 0.05 |
| `min_child_weight` | 5 |
| `subsample` | 0.8 |
| `colsample_bytree` | 0.8 |
| `lambda` | 1 |
| `alpha` | 0 |
| `gamma` | 0 |
| `nthread` | 1 |
| `seed` | 42 |

## Interventional mediation grids

Natural direct/indirect effects (Pearl, 2001; Robins & Greenland, 1992; VanderWeele, 2015)
require cross-world assumptions that fail under intermediate confounding. *Interventional*
(randomised interventional) effects (Vansteelandt & Daniel, 2017) and *stochastic*
intervention mediation (Díaz & Hejazi, 2020; Hejazi et al., 2023) weaken those assumptions.
Liu, Williams, Rudolph & Díaz (2024) unify modern mediation estimands with MTPs; the R package
`crumble` (Liu et al., 2025 tutorial) is a software companion.

In the CDCS package set, mediation estimation is owned by
[CausalMediation.jl](https://simonab.github.io/CausalMediation.jl/dev/), where
`CausalMediation.run_mediation` is the preferred entry point. `CausalTargeted`
provides compatibility façades (`run_mediation_grid`, `mediation_n_mc_sweep`,
`mediation_stability_summary`, `build_mediation_fold_cache`) that delegate to
`CausalMediation.jl` once the weak dependency is loaded.

| Topic | Primary sources | CausalMediation / façade surface |
|-------|-----------------|----------------------------------|
| Stochastic mediation (in)direct effects | Díaz & Hejazi (2020), *JRSS-B* ([doi](https://doi.org/10.1111/rssb.12362)) | Conceptual basis for continuous-A mediation |
| Stochastic interventional effects with intermediate confounding | Hejazi et al. (2023), *Biostatistics* ([doi](https://doi.org/10.1093/biostatistics/kxac002)) | Design target for robust mediation contrasts |
| Unified targeted mediation + MTP | Liu et al. (2024), [arXiv:2408.14620](https://arxiv.org/abs/2408.14620) | `CausalMediation.run_mediation` (`run_mediation_grid` façade), `MediationContrast` |
| Software companion (R) | Liu et al. (2025), [arXiv:2604.09902](https://arxiv.org/abs/2604.09902) | Estimand catalogue; Julia uses mediation names |
| Classical mediation textbook | VanderWeele (2015) | Interpreting NDE/NIE vs interventional contrasts |

**Implementation note.** The compatibility façade `run_mediation_grid` (delegating
to `CausalMediation.jl`, where `CausalMediation.run_mediation` is preferred)
estimates TE / NDE / NIE under continuous MTP shifts via nested Monte Carlo and
cross-fitted nuisances. Nested-MC variability is first-class: the façade helpers
`mediation_n_mc_sweep` and `mediation_stability_summary` quantify SE and sign
stability across `n_mc` (essential at small *n*).

A minimal mediation DAG (`A → M → Y`, `A → Y`) for interpreting those contrasts:

```@example methods-mediation
using DAGMakie, CairoMakie

fig, _ax, _p = dagplot_mediation(["A", "M", "Y"])
fig
```

**Fold/δ cache.** `build_mediation_fold_cache` (a compatibility façade
delegating to `CausalMediation.jl`, alongside the LMTP analogue in
`CausalTargeted`) reuses outcome / mediator / exposure fits across δ within
folds—same statistical estimand, lower wall time.

## Positivity and support

Positivity (overlap) is necessary for identification of interventional means
(Hernán & Robins, 2020; Petersen et al., 2012). MTPs are often *designed* so that shifted
exposures remain in the support of the observed treatment law (Díaz et al., 2023).

| Topic | Primary sources | CausalTargeted surface |
|-------|-----------------|------------------------|
| Diagnosing positivity violations | Petersen et al. (2012) | `positivity_report`, `positivity_markdown` |
| Clamp / support diagnostics under additive shifts | LMTP practice (Díaz et al., 2023) | support / clamp helpers in `mtp_common.jl`; grid `positivity=true` |

## Sensitivity to unmeasured confounding

Even with correct adjustment sets, estimates can tip under omitted confounding. CausalTargeted
exposes **diagnostic** tipping-point and partial-*R*² calibrations inspired by Cinelli &
Hazlett (2020); complementary classical tools include VanderWeele & Ding (2017) E-values and
Rosenbaum (2002) sensitivity models.

| Topic | Primary sources | CausalTargeted surface |
|-------|-----------------|------------------------|
| Partial *R*² / robustness-value style OVB | Cinelli & Hazlett (2020), *JRSS-B* | `partial_r2_calibration`, `sensitivity_report` |
| E-value | VanderWeele & Ding (2017) | Cite for reporting; not duplicated here |
| Discovery as *sensitivity*, not oracle | Pearl (2009); Spirtes et al. (2000) | `discovery_adjustment_sensitivity`, `merge_discovery_sensitivity!` |

**Never** silently replace a user DAG with a discovery graph in production defaults.

## Outcome paths and model choice

Biological and trial endpoints differ in support, time structure, and whether
zero inflation is scientifically primary. The table below maps common patterns
to **CausalTargeted** engines. All targeted paths share cross-fitted nuisances,
optional `handle_missing`, and `cluster=` sandwich SEs where noted. None of these
replace identification: pair with CausalDynamics certificates and the query
ladder (association → intervention → counterfactual).

| Outcome pattern | Primary estimand | Engine / API | When to prefer |
|-----------------|------------------|--------------|----------------|
| Continuous scalar under static arm | ``E[Y \mid \mathrm{do}(A)]`` | `run_discrete_lmtp` / `run_lmtp_grid` | Single visit or summary outcome |
| Binary presence ``I(Y>0)`` | Risk difference / probability | `run_discrete_lmtp` + `family_outcome=:binomial` ([#34](https://github.com/SimonAB/CausalTargeted.jl/issues/34)) | Infection, detection, any ``\{0,1\}`` endpoint |
| Zero-inflated semi-continuous | ``P(Y>0)`` **and** ``E[Y \mid Y>0]`` | `run_two_part_discrete_lmtp_contrast` ([#35](https://github.com/SimonAB/CausalTargeted.jl/issues/35)) | Parasite EPG, shedding scores: presence co-primary |
| Repeated Gaussian, static treatment | Visit-specific ``τ(t)`` (marginal) | `run_repeated_outcome_msm` (TMLE/IF) | Nonparametric profile + joint ``\widehat{\Sigma}`` |
| Repeated Gaussian, static treatment | LS-mean-style contrast (parametric) | `fit_mmrm` / `run_mmrm` ([#25](https://github.com/SimonAB/CausalTargeted.jl/issues/25); `using MixedModels`) | Trial-style reference beside MSM/LMTP |
| Repeated count / overdispersion, static treatment | Marginal g-comp on count scale | `mixed_g_computation` (NB2 ext) | Hierarchical reference; not LMTP |
| Time-varying treatment | Sequential LMTP | `run_sequential_lmtp` | ``A_t`` shifts or factor policies |
| Count / overdispersed integer | ``E[Y \mid \mathrm{do}(A)]`` on count scale | `run_discrete_lmtp` + `family_outcome=:poisson` or `:negbin` ([#36](https://github.com/SimonAB/CausalTargeted.jl/issues/36)) | Parasite totals, colony counts; prefer two-part when zeros are co-primary |

**Two-part hurdle LMTP.** Build `presence` (``I(Y>0)``) and `intensity` (e.g.
`log(y)` on positives, with `missing` when ``Y=0``). Presence uses binomial
outcome nuisances; intensity fits on the positive subsample only, so the
reported contrast is **conditional on observed infection**, not the marginal
``E[Y \mid \mathrm{do}(A)]`` unless you define a composite estimand separately.

```julia
res = run_two_part_discrete_lmtp_contrast(
    df, :grid_type;
    presence = :fec_bin,
    intensity = :fec_logpos,
    arm_hi = "SS", arm_ref = "R", levels = ["R", "SS", "SC"],
    baseline = [:weight],
    family_presence = :binomial,
    cluster = :mouse_id,
)
res.presence.estimate    # co-primary: infection risk difference
res.intensity.estimate   # secondary: log-burden among positives
```

Use `suggest_family_outcome` or `recommend_run_options(n; outcome=col)`
to set `family_outcome` for single-outcome runs. For DAG faithfulness on hurdle
nodes, see the next section; for repeated Gaussian visits, compare MSM (IF) with
MMRM (parametric) on the same panel before interpreting biology.

## Hurdle CI testing

Zero-inflated biological outcomes are often operationalised as a **two-part
hurdle**: presence ``I(Y > 0)`` and log intensity among positives. Gaussian
partial correlation on ``\log(1 + Y)`` is misspecified for faithfulness checks
on those nodes.

Use partial correlation for continuous block variables. Use
`test_implied_hurdle_independences` when a statement involves a
hurdle-split node (binomial presence GLM; Gaussian intensity GLM among
positives). String / categorical predictors (e.g. `grid_type`) use StatsModels
`DummyCoding`, aligned with discrete LMTP ([#34](https://github.com/SimonAB/CausalTargeted.jl/issues/34))
and two-part LMTP ([#35](https://github.com/SimonAB/CausalTargeted.jl/issues/35)).

```julia
results = test_implied_hurdle_independences(
    statements, df,
    Dict(:fec => (:fec_bin, :fec_intensity), :eimeria => (:eimeria_bin, :eimeria_intensity)),
)
```

## Identification certificates (CausalDynamics bridge)

Estimation attaches provenance via `identification_certificate` / `attach_run_metadata!`.
Upstream ID uses Pearl’s do-calculus toolkit (Pearl, 2009; Shpitser & Pearl, 2006) and
g-methods (Robins, 1986; Robins, 2000). Time-indexed queries use
`TemporalDAGSpec` / `unroll_temporal_dag` / `TemporalEffectQuery` in CausalDynamics
(see that package’s [References](https://simonab.github.io/CausalDynamics.jl/dev/references/)).

## Small-*n* profile

Conservation biology, ecology, and early trials often have tens to low hundreds of units.
`recommend_folds`, `SMALL_N_SL_LEARNERS`, and `recommend_run_options` encode memory-safe,
positivity-aware defaults (`parallel=false`, higher mediation `n_mc` when `n` is small).
See the [Small-*n* checklist](small_n.md).

## What we deliberately do *not* claim

- Full parity with every option in R `lmtp` / `crumble` (GPU Riesz nets and all
  mediation estimand flavours).
- That tipping-point / partial-*R*² helpers replace design-based identification.
- That Super Learner at *n* ≈ 30 recovers oracle rates—diagnostics exist precisely because
  they often do not.

## Boundary with confounded offline reinforcement learning

Recent causal offline-RL work studies continuous-action policy learning when the
behaviour policy uses latent state that is only partially recorded in the offline
dataset. That problem is adjacent to, but not the same as, LMTP estimation:
`CausalTargeted` estimates declared treatment-policy functionals, whereas
offline-RL algorithms learn value functions and policies under sequential
feedback. The package therefore does not expose flow-matching Q-learning. A
future bridge may consume CausalDynamics observation and policy declarations, but
robust lower-bound objectives and expressive continuous-action learners belong in
an optional RL extension or separate package.
