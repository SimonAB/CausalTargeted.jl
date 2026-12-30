# Estimate prevalence with intermittent reference measurements

```@meta
CurrentModule = CausalTargeted
```

At five visits to a cohort of animals, a cheap instrument gives a score for every
animal. A reference test establishes infection status at entry and then only
for some animals. Can we estimate prevalence at the last visit more precisely
by retaining the scores, even when they systematically overpredict infection?

[Angelopoulos et al. (2023)](https://doi.org/10.1126/science.adi6000) use
predictions to improve inference while retaining direct measurements as the
basis for correction. For repeated outcomes the chance of obtaining a
measurement may itself depend on previous results
([Robins, Rotnitzky & Zhao, 1995](https://doi.org/10.1080/01621459.1995.10476493)).
We implement visit-additive prediction-powered inference (VA-PPI) from
[Li, Chen & Wu (2026), §§2–4](https://arxiv.org/html/2612.15781v1), a preprint.
Here the target is descriptive. An intervention effect would require its own
identification argument.

## From the process to the record

Run `julia --project=. --threads=auto examples/ppi_surveillance.jl` from the
package checkout. The example simulates independent animals with persistent
risk differences and serially dependent infection. It generates the complete
panel with `CausalDynamics`, then applies a separate observation mask to each
visit. A previously recorded positive increases the probability of testing.
Animals can return after a missed test.

```@example ppi
using CausalTargeted, DataFrames, Statistics, StableRNGs
include(joinpath(pkgdir(CausalTargeted), "examples", "ppi_surveillance.jl"))
s = ppi_surveillance()
first(select(s.data, :risk, :y1, :y2, :pred2, :p2, :y3), 6)
```

Column `y1` corresponds to model time zero. A row with `y2 = missing` still
has an instrument score `pred2` and a probability `p2` of reference testing.
The example stipulates an external scoring rule based on a noisy measurement.
Predictions use the same inputs whether the test was performed or missed.
The unmasked sample outcomes in `s.oracle` are for simulation checks only.

```@example ppi
spec = LongitudinalPPISpec(;
    s.outcomes, s.predictions, s.times, structurally_observed = [1],
    observation = KnownObservation(s.probabilities),
    target = VisitMeans(), provenance = :synthetic,
)
base = run_longitudinal_ppi(s.data, spec; method = :wov)
filtered = run_longitudinal_ppi(s.data, spec; method = :va_ppi_f)
exact = run_longitudinal_ppi(s.data, spec; method = :va_ppi_m)
@assert filtered.wov ≈ base.estimate
@assert filtered.estimate ≈ base.estimate - filtered.augmentation * filtered.contrasts
DataFrame(time = s.times, population = s.truth, wov = base.estimate,
          filtered = filtered.estimate, missing_exact = exact.estimate,
          se_wov = base.se, se_filtered = filtered.se, se_exact = exact.se)
```

Population prevalence starts at 0.20 and follows
``q_{t+1}=0.21+0.52q_t`` after averaging over the two equally frequent
risk groups. For a hand check, recover the last weighted observed visit-set
(WOV) estimate and compare it with the mean obtained by filling gaps with scores.

```@example ppi
recorded = s.mask.observed[:, end]
weights = 1 ./ s.data.p5[recorded]
wov = sum(weights .* s.data.y5[recorded]) / sum(weights)
@assert wov ≈ last(base.estimate)
filled = mean(coalesce.(s.data.y5, s.data.pred5))
(; wov, filled, population = last(s.truth), complete_sample = mean(s.oracle[:, end]))
```

A population mean and the corresponding complete-sample mean differ through
sampling variability. Filling gaps can introduce additional systematic error.
A single realisation cannot establish bias or confidence interval coverage.

## Why the contrasts are centred

Write ``R_{it}`` for observation and ``p_{it}`` for its conditional
probability along the realised history. Given all outcomes, covariates and
past indicators, the probability must depend only on observed history
(sequential MAR). Both recording and non-recording must remain possible at
each non-structural visit. For an estimating contribution requiring visits
in ``I_j``, the WOV weight is
``\prod_{t\in I_j} R_{it}/p_{it}``. Only those visits enter the product,
even if the history used to calculate a probability includes intervening
visits. See [Li et al., Assumption 1 and Lemma 1](https://arxiv.org/html/2612.15781v1#S3).

For a singleton visit, calculate the mean predicted value among observed
animals weighted by ``1/p_{it}``. Subtract either the mean prediction among
all animals (filtered, F) or the mean among unobserved animals weighted by
``1/(1-p_{it})`` (missing-exact, M). Both differences converge to zero
under [Assumption 2 and Lemma 2](https://arxiv.org/html/2612.15781v1#S3).
For larger sets, F retains everyone observed at the unmasked visits, while
M requires the exact response pattern. A mask that would hide a structural
visit is inadmissible. That set then contributes predictions for all its
entries with unit weight to each reference equation (§3.3.2, eq. 6).

The observed-minus-reference differences form a vector ``\widehat\Delta``.
The augmented estimator subtracts ``\widehat W\widehat\Delta`` from WOV.
The coefficient is estimated by regressing the subject influence contributions
of WOV on those of the contrasts. The optimal population projection cannot
increase asymptotic variance relative to WOV. Neither reference dominates in
general ([Theorem 1, Corollary 1 and Remark 2](https://arxiv.org/html/2612.15781v1#S4)).
Review `filtered.diagnostics` for support and rank. An empty reference group
can prevent a fit even when WOV is available. Inspect `null_columns` for
contrasts discarded because their influence contributions are negligible
at the scale of the reference fits. A constant score, for instance, gives no
information about a marginal mean. With no informative contrasts the result
reduces to WOV. Use `masks=:minimal` or prespecified patterns to limit the
number of contrasts when long visit sets would give many sparse patterns.

## Estimate recording probabilities and changes

Use a visit-specific logistic model when the recording probabilities have to
be estimated from the cohort. The example records whether the previous test
was positive. A missing result and a recorded negative both imply that no
positive was recorded, while the outcome column preserves the distinction.

```@example ppi
change = LongitudinalPPISpec(;
    s.outcomes, s.predictions, s.times, structurally_observed = [1],
    observation = LogisticObservation(s.histories),
    target = VisitMeanChange(1, 5), provenance = :synthetic,
)
fit = run_longitudinal_ppi(s.data, change; method = :va_ppi_f)
(; change = only(fit.estimate), lower = only(fit.ci_lower), upper = only(fit.ci_upper))
```

The change uses the joint covariance of the visit means. Fitted recording
models also contribute to the subject-level sandwich through their scores
([Supplementary §S3.7](https://arxiv.org/html/2612.15781v1)).
Supplying estimated probabilities as known would omit that contribution.
If testing depends on unmeasured current disease after conditioning, the
argument for these weights fails. Try `ppi_surveillance(mnar=true)` to
explore this failure.

### How much precision did the score buy?

Across 1,000 simulated cohorts of 1,200 animals, the final prevalence was
0.4201 in the generating population. We fitted the visit-specific logistic
models above and used the same recording draws at both noise levels.
The table gives the empirical standard deviation in percentage points and
coverage of nominal 95% intervals. All fits returned estimates.

| Instrument noise SD | Estimator | Empirical SD | Coverage |
|---|---|---:|---:|
| 0.35 | WOV | 1.89 | 95.6% |
| 0.35 | VA-PPI-F | 1.66 | 94.8% |
| 0.35 | VA-PPI-M | 1.66 | 94.8% |
| 3.00 | WOV | 1.89 | 95.6% |
| 3.00 | VA-PPI-F | 1.89 | 95.7% |
| 3.00 | VA-PPI-M | 1.89 | 95.3% |

The less noisy score reduced sampling variation. With much noisier readings,
little precision remained to gain. In a separate negative control current
unrecorded infection also influenced testing. Coverage then fell to 60.7%
for F and 53.8% for M. The same predictor cannot justify sequential MAR.
See the [simulation protocol](https://github.com/SimonAB/CausalTargeted.jl/blob/main/STRESS.md#longitudinal-prediction-powered-inference)
for seeds, drivers and scope.

## When two measurements are needed together

A slope between times ``t<s`` depends on both outcomes. Here a second
synthetic study has an underlying slope of 0.4 units per year. A noisy
instrument tracks the same underlying trend. Each follow-up independently
supplies a reference measurement with probability 0.8.

```@example ppi
rng = StableRNG(813)
n = 800
times = [0.0, 1.0, 3.0]
p = repeat([1.0 0.8 0.8], n, 1)
measurements = DataFrame()
level = randn(rng, n)
for (j, t) in enumerate(times)
    signal = level .+ 0.4t
    measurements[!, Symbol(:y, j)] = apply_observation_mask(
        signal .+ randn(rng, n), rand(rng, n) .< p[:, j])
    measurements[!, Symbol(:pred, j)] = signal .+ 0.5 .* randn(rng, n)
end
function slope_fit(sets)
    slope = LongitudinalPPISpec(;
        outcomes = [:y1, :y2, :y3], predictions = [:pred1, :pred2, :pred3],
        times, structurally_observed = [1], target = PairwiseSlope(),
        observation = KnownObservation(p), visit_sets = sets, provenance = :synthetic,
    )
    r = run_longitudinal_ppi(measurements, slope; method = :va_ppi_f)
    return (; slope = only(r.estimate), se = only(r.se))
end
(pairs = slope_fit(:pairwise), trajectories = slope_fit(:trajectory))
```

The two fits use the same smoothed median slope equation. An animal with
measurements at years zero and three can contribute that pair despite a gap
in year one. Requiring the whole trajectory loses this contribution to WOV.
See [Li et al., §5.2 and Supplementary §S5.3](https://arxiv.org/html/2612.15781v1#S5).

### Binary transition and acquisition probabilities

Two dedicated targets apply the visit-additive estimating equations of
[Li, Chen & Wu (2026), §§3–4](https://arxiv.org/html/2612.15781v1) to
descriptive binary state transitions between ordered visits ``1 \le s < t``:

- [`VisitPairTransition`](@ref) estimates the joint transition probability
  ``\theta = \Pr(Y_{is}=0, Y_{it}=1) = \mathbb{E}[(1 - Y_{is}) Y_{it}]``
  for one or more pairs ``(s, t)`` on the pair visit set ``\{s, t\}`` with
  product weight ``w_i = (R_{is}/p_{is})(R_{it}/p_{it})`` and prediction proxy
  ``(1 - \widehat{Y}_{is}) \widehat{Y}_{it}``.
- [`ConditionalAcquisition`](@ref) estimates the conditional acquisition
  probability ``\psi = \Pr(Y_{it}=1 \mid Y_{is}=0) = \mathbb{E}[(1 - Y_{is}) Y_{it}] / \mathbb{E}[1 - Y_{is}]``
  via a stacked two-component estimating equation for the numerator
  ``\theta_{\mathrm{num}}`` (visit set ``\{s, t\}``) and denominator
  ``\theta_{\mathrm{den}}`` (visit set ``\{s\}``), followed by the
  delta-method influence function
  ``\phi_{\psi, i} = (\phi_{\mathrm{num}, i} - \psi\,\phi_{\mathrm{den}, i}) / \theta_{\mathrm{den}}``.
  When the observed numerator is empty, ordinary standard errors and intervals
  are withheld with `diagnostics.inference_status = :empty_numerator`; when
  linear Wald intervals cross ``[0, 1]`` or the estimate lies on the boundary,
  intervals switch to logit-scale or ``[0, 1]``-clipped Wald bounds.

```@example ppi
joint = LongitudinalPPISpec(;
    s.outcomes, s.predictions, s.times, structurally_observed = [1],
    observation = KnownObservation(s.probabilities),
    target = VisitPairTransition([(1, 2), (2, 5)]), provenance = :synthetic,
)
acq = LongitudinalPPISpec(;
    s.outcomes, s.predictions, s.times, structurally_observed = [1],
    observation = LogisticObservation(s.histories),
    target = ConditionalAcquisition(1, 5), provenance = :synthetic,
)
(; joint = run_longitudinal_ppi(s.data, joint; method = :va_ppi_f).estimate,
   acquisition = only(run_longitudinal_ppi(s.data, acq; method = :va_ppi_f).estimate))
```

## Scope and API

Use independent subjects (or pass `cluster` to `run_longitudinal_ppi` for
cluster-robust sandwich covariance), a common schedule, and numeric history
covariates (`LogisticObservation` handles missing history covariates via mean
imputation plus a missingness indicator). `CausalDynamics.joint_uncertainty`
converts a [`LongitudinalPPIResult`](@ref) for downstream uncertainty
propagation. With `retain = :influence`, the rows represent independent
subjects or, when clustered, the sum of subject contributions in each
cluster. Rescaling preserves the fitted sandwich and any degrees-of-freedom
correction. An empty acquisition numerator withholds inference in either
representation. The reason appears in `metadata.diagnostics.inference_status`.

Supply one prediction per visit, valid under every mask used. In particular,
avoid training on the analysis cohort or using a masked outcome to construct
its own prediction. The implementation cannot infer the provenance of a column.
The default sandwich is uncorrected. The finite-sample adjustments in the
paper's simulations are described in Supplementary §S5.1.

```@docs
LongitudinalPPISpec
KnownObservation
LogisticObservation
VisitMeans
VisitMeanChange
VisitPairTransition
ConditionalAcquisition
LongitudinalLinearModel
PairwiseSlope
run_longitudinal_ppi
LongitudinalPPIResult
```

## When the observation model is wrong

Suppose our linear regression uses a proxy and an external model of the
conditional mean of the outcome. They play different roles. The latter
estimates the error induced by weighting. The proxy can still add precision
after we subtract that error. For an intercept-only regression, compare
the weighted mean of the conditional means with their mean across the
whole cohort. What should happen to the difference if our weights are right?

The experimental implementation follows
[Li et al., Theorem 2 and Supplement §S3.9, equations S18–S21](https://arxiv.org/html/2612.15781v1).
Write the two roots for the conditional score as
``\hat\zeta_{\rm obs}`` and ``\hat\zeta_{\rm full}``. The corrected base is
``\hat\theta_{\rm WOV}-\hat\zeta_{\rm obs}+\hat\zeta_{\rm full}``.
The augmentation matrix is estimated again using this corrected base.

In this simulation the unobserved outcome is the sum of a recorded
covariate and an independent innovation. We know the conditional mean
from the generating mechanism. A second instrument measures the same
outcome with additional noise. Its score is calibrated for the regression
on the covariate. The chance of recording is higher at larger covariate values.

```@example ppi
rng_dr = StableRNG(132)
x = randn(rng_dr, 1200)
y = x + randn(rng_dr, 1200)
p_record = 0.5 .+ 0.25 .* tanh.(x)
study = DataFrame(x=x, q=copy(x), proxy=y + randn(rng_dr, 1200),
                  recorded=apply_observation_mask(y, rand(rng_dr, 1200) .< p_record))
working = LongitudinalPPISpec(outcomes=[:recorded], predictions=[:proxy],
    target=LongitudinalLinearModel([[:x]]), provenance=:synthetic,
    observation=LogisticObservation([Symbol[]]))
dr = run_dr_longitudinal_ppi(study, working; conditional_means=[:q])
(; coefficients=dr.estimate, se=dr.se, correction=dr.diagnostics.correction_roots)
```

The working intercept-only recording model omits the covariate. Here the
outcome regression already has zero conditional score at the true
coefficients, so the population correction vanishes (Supplement §S3.9).
With previous observed outcomes predicting future residuals, this
simplification generally fails. In either case the second route to validity
requires the true and fitted recording probabilities to depend only on the
common conditioning information, correct conditional means and a
conditionally centred prediction score. An unbiased prediction on average
can still violate the last condition. The implementation conditions on
external nuisance fits and does not fit the conditional means to this cohort.

```@docs
run_dr_longitudinal_ppi
```

### Validation limits

We varied the observation model, correction and prediction calibration in
1,000 simulated cohorts of 5,000 subjects under the history-dependent
mechanism in [Supplement §S5.4](https://arxiv.org/html/2612.15781v1).
For the misspecified intercept-only observation model, the correct
conditional means and calibrated predictions gave 94.5–96.2% coverage
across coefficients and references. Adding a quadratic prediction error
with zero marginal mean reduced coverage to zero for some coefficients.
An accurate conditional-mean model alone cannot protect the augmented fit.

With correctly specified recording probabilities and the quadratic error,
the first covariate coefficient (truth 1) had bias −0.00060 for DR-F and
−0.00056 for DR-M. Both exceeded three Monte Carlo standard errors, despite
94.0% and 94.1% coverage. The corresponding biases without the DR correction
were −0.00068 and −0.00063. These paired results warrant caution about
finite-sample bias with miscalibrated predictions. The DR interface remains
experimental. No clinical outcomes or empirical infection data were used.
