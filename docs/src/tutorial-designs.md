# Effects across cohorts, clusters and populations

```@meta
CurrentModule = CausalTargeted
```

## Transport to a population with different baseline composition

A study reports a treatment effect in the source population. The target
population contains a different mix of individuals, and baseline
characteristics can modify the effect. [`run_transport_dr`](@ref) combines
source outcome regressions evaluated on target individuals with a correction
based on inverse participation odds and source treatment propensities.
The augmented estimator is consistent if the outcome regressions are
correct, or if both probabilities are correct, under identification and
regularity conditions. This implementation fits same-sample additive OLS
and logistic nuisance models, with clipped probabilities. [Dahabreh et al. (2020)](https://doi.org/10.1002/sim.8426)
develop the augmented inverse-odds construction for trials.

Here treatment is randomised in the source. The source distribution of the
baseline covariate is centred at zero, while the target distribution is
centred at one. The individual treatment contrast is `1 + 0.8x`, so the
target effect averages to 1.8. Only the covariate is observed in target rows.

```@example transport
using CausalTargeted, DataFrames, StableRNGs, Statistics

rng = StableRNG(81)
n_source, n_target = 1000, 600
x_source = randn(rng, n_source)
x_target = 1 .+ randn(rng, n_target)
a_source = rand(rng, 0:1, n_source)
y_source = 0.4 .* x_source .+ a_source .* (1 .+ 0.8 .* x_source) .+
           0.5 .* randn(rng, n_source)
stacked = DataFrame(
    x = vcat(x_source, x_target),
    A = vcat(a_source, fill(missing, n_target)),
    Y = vcat(y_source, fill(missing, n_target)),
    domain = vcat(fill(:source, n_source), fill(:target, n_target)),
)
transported = run_transport_dr(stacked, :Y, :A, [:x], :domain; target_domain = :target)
(target_row_average = mean(1 .+ 0.8 .* x_target),
 estimate = transported.estimate,
 interval = (transported.ci_lower, transported.ci_upper))
```

Transport requires source treatment exchangeability and treatment overlap,
as well as source support for target covariates. The conditional potential
outcome means must transfer between domains for the arm means to be causal.
If an observational source replaces the randomised source, the analyst must
also justify control for treatment confounding. The interval uses the
first-order augmented score with independent sampled rows. Poor overlap,
active clipping or misspecified working models can affect both estimation
and coverage.

## Policy adoption at different times

When groups adopt a policy in different years, define a pre-adoption visit
and a defensible comparison group for each adoption cohort and follow-up
visit. [`run_did_2x2`](@ref) uses paired outcome changes within units.
Supplying baseline covariates activates the panel doubly robust ATT
estimator of [Sant’Anna & Zhao (2020), Theorem 1](https://doi.org/10.1016/j.jeconom.2020.06.003),
with an OLS control-change model, clipped logistic propensities and a
parametric sandwich. The default unconditional fit relies on parallel
untreated trends without covariate adjustment.

With one treated unit (a single state adopting a policy, say) the estimators
return the contrast but report `NaN` for the standard error and interval,
since the data hold no information on variation between treated units. Methods
for few treated units rest on additional assumptions, for example
[Conley & Taber (2011)](https://doi.org/10.1162/REST_a_00049), and are not
implemented here.

[`run_did_staggered`](@ref) applies these comparisons to cohort–time cells.
`:not_yet_treated` selects units that remain untreated through the comparison
visit, including the never-treated. Identification requires an appropriate
parallel-trends assumption and absence of anticipation relative to that
choice. [`aggregate_did`](@ref) computes an equal-weight cell average, with
unit-level covariance across cells when influence metadata is present.
The target differs from summaries weighted by treated cohort size or time
since adoption. The estimator follows the cohort–time design of
[Callaway & Sant’Anna (2021)](https://doi.org/10.1016/j.jeconom.2020.12.001)
with pointwise intervals.

## Spillovers within clusters

In an intervention assigned individually in schools or field sites, an
individual’s outcome may depend on which peers receive treatment.
[`run_partial_interference`](@ref) compares two policies that assign treatment
independently to members of each cluster with specified Bernoulli
probabilities. A direct effect changes own treatment at a chosen allocation
probability. A spillover effect changes that probability while holding own
treatment at control. The overall effect changes the allocation probability
for everyone. [Hudgens & Halloran (2008)](https://doi.org/10.1198/016214508000000292)
define the contrasts, and [Liu, Hudgens & Becker-Dreps (2016)](https://doi.org/10.1093/biomet/asw047)
develop stabilised weighting and variance estimation.

With `allocation = :targeted`, members can have different treatment
probabilities even when the cluster mean is constant. For example, with
two distinct scores, `target_strength = 100`, a policy mean of 0.01 and
`clip = 0.001`, the probabilities are 0.001 and 0.019. The calculation
solves for the mean after clipping. For a requested mean below twice
`clip`, the lower bound falls to half that mean. The complementary rule
applies near one. Constant scores and zero strength both recover a uniform
policy.

To estimate a direct
effect, set each member’s treatment in turn and average over their peers’
assignments. The numerator of the weight then contains only the peers’
policy probabilities. The denominator still includes the probability of
the observed assignment to the whole cluster. The overall effect uses
everyone’s policy probabilities. Under blocking, joint inference centres
all effect scores within the same blocks and uses each block’s sample
covariance weighted by its squared share of clusters.

The implementation uses equal-weight clusters, a pooled logistic product
model for the observed joint assignments, and a cluster-level sandwich
with a Student reference distribution. It requires independent clusters,
no interference between clusters, conditional exchangeability of the
assignment vector and adequate joint support. Even moderate marginal
overlap can hide severe joint overlap problems in large groups. The
product model assumes assignments are conditionally independent given
the supplied covariates.

## Alternative designs for hidden confounding

[`run_iv_estimator`](@ref) fits linear two-stage least squares with one excluded
instrument and reports a weak-instrument-robust confidence set for the linear IV
coefficient. For an unadjusted binary instrument and treatment, interpreting
the Wald ratio as a complier effect requires relevance, independence, exclusion
and monotonicity. [Angrist, Imbens & Rubin (1996)](https://doi.org/10.1080/01621459.1996.10476902)

For each candidate coefficient ``\beta``, the Anderson–Rubin test regresses
``Y - \beta A`` on the instrument and included covariates, then tests whether
the instrument coefficient is zero. The implementation uses an HC1 covariance
and an asymptotic chi-squared reference. Its validity requires independent
observations and a valid linear IV moment with nondegenerate variance at the
true coefficient. Weak first-stage relevance does not change that test's
reference distribution asymptotically. [Anderson & Rubin (1949)](https://doi.org/10.1214/aoms/1177730090),
[Andrews, Cheng & Guggenberger (2020), §3](https://doi.org/10.1016/j.jeconom.2020.04.027)

```@example iv-membership
using CausalTargeted, DataFrames, Random

rng = Xoshiro(13)
n = 400
Z = randn(rng, n)
U = randn(rng, n)
A = 0.12 .* Z .+ U .+ randn(rng, n)
Y = 2 .* A .+ (1 .+ abs.(Z)) .* U .+ randn(rng, n)
fit = run_iv_estimator(DataFrame(; Z, A, Y), :Y, :A, :Z)
fit.confidence_set
```

`confidence_set` contains the closed intervals of candidate values accepted by
the test. It can contain an ordinary bounded interval, an unbounded interval,
two disjoint tails, or all real values. An empty vector indicates rejection of
every candidate. The squared coefficient and its HC1 variance are both quadratic
in ``\beta``, so the inversion can find the whole set without a search grid.
[Davidson & MacKinnon (2014), §3](https://doi.org/10.1111/ectj.12015)

The 2SLS point estimate and conventional Wald interval are supplied alongside
the confidence set. The Wald interval can be unreliable under weak relevance.
`wald_status == :weak_instrument` flags that interval as descriptive when the
robust first-stage F statistic is below 10. This threshold is a heuristic, and
the Anderson–Rubin set is computed regardless of F. If the sample first-stage
coefficient is numerically zero, the set is still computed and the 2SLS output
is marked `:unavailable`. [Andrews, Stock & Sun (2019), §§4–5](https://doi.org/10.1146/annurev-economics-080218-025643)

Check membership in the union of intervals. For example, to determine whether
zero belongs to the confidence set in the preceding example, use

```@example iv-membership
any(lo <= 0 <= hi for (lo, hi) in fit.confidence_set)
```

For two disjoint tails, a value in the gap was rejected. Reporting only the
outer endpoints would fill that gap. An all-real set excludes no candidate,
so even a procedure with good repeated-sampling coverage can give little
information about the effect. An empty set records a completed test that
rejected every candidate. Keep it distinct from a failed fit or a missing
confidence set. A singular instrument design raises an error before inversion.

When assessing a study design by simulation, report how often each shape
occurs alongside coverage. Label summaries of finite widths with the number
of bounded sets contributing to them. Under pronounced heteroskedasticity,
check the finite-sample behaviour of the HC1 test at the intended sample
size. Its asymptotic reference alone cannot establish that the nominal
coverage holds in a small sample.

[`run_frontdoor_estimator`](@ref) uses a single mediator satisfying Pearl’s
front-door criterion given the specified covariates. It uses parametric
linear or logistic nuisance models, with Gaussian quadrature where needed.
Binary treatment gives a treatment contrast. Continuous treatment gives a
model-based average derivative, which measures local response rather than a
finite exposure shift. The implementation bounds ratios in magnitude at 50, log ratios at
±40 and residual scales below at 0.000001. It guards fitted binary
probabilities at 0.001 and 0.999, using only the lower bound on the observed
mediator likelihood for a continuous exposure. Inspect `score_diagnostics`
for counts of modified evaluations. When a bound changes the score, the
point estimate is retained with `inference_status = :modified_score` and
the ordinary standard error and confidence limits are withheld. Zero counts
do not establish adequate overlap.
[Pearl (1995)](https://doi.org/10.1093/biomet/82.4.669)
and [Fulcher et al. (2020), Theorem 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC7845925/)
give the identification and the influence-function construction for the
binary treatment contrast under the front-door conditions.

For a continuous exposure and mediator, a few observations can dominate
the derivative even if no fitted ratio reached the cap. In the Gaussian
working model, centre both variables given the baseline covariates. Write
``A \sim N(0,s^2)`` and ``M = aA + \epsilon`` with independent
``\epsilon \sim N(0,t^2)``. For the squared derivative weight the integral
over the observed law contains, up to constants, the factor

```math
m^2 \exp\left(-\frac{m^2}{t^2+a^2s^2}
+\frac{(m-ax)^2}{2t^2}-\frac{x^2}{2s^2}\right).
```

Here ``x`` is the exposure value. Integrating over ``x`` first requires
``t^2>a^2s^2`` and replaces the last two terms in the exponent by
``m^2/[2(t^2-a^2s^2)]``. The remaining integral is finite when
``t^2>3a^2s^2``. The field `gaussian_ratio_index` reports the fitted
``3a^2s^2/t^2``. At or above one, the software withholds ordinary intervals.
This calculation concerns the weight under the fitted model. It cannot
guarantee adequate precision in a particular sample.

For a continuous mediator and outcome, an alternative is to specify two
additive linear conditional means before looking at the estimates.
[Gupta, Lipton & Childers (2021)](https://proceedings.mlr.press/v161/gupta21b.html)
analyse the linear frontdoor product. This implementation combines the
two fitted slope scores row by row using the product rule. Their empirical
covariance enters the standard error because they share the same sample.

```@example
using CausalTargeted, DataFrames, Random
rng = Xoshiro(71)
u, e, v, r = eachcol(randn(rng, 600, 4))
A = u + e
M = 1.5A + v
Y = 2M + u + r
data = DataFrame(; A, M, Y)
score = run_frontdoor_estimator(data, :Y, :A, :M)
linear = run_frontdoor_estimator(data, :Y, :A, :M; estimator = :linear_product)
@assert score.gaussian_ratio_index > 1 && isnan(score.se)
@assert isfinite(linear.se)
(; score.inference_status, linear.estimate, linear.se)
```

The structural slope is 3. The linear estimate assumes the two linear
mechanisms and independent observations. First-order inference can fail
when both slopes are close to zero. The Workbench never switches methods
automatically.

#### Supported uses and failure modes

- **One-step (`estimator = :onestep`).** Requires Pearl's front-door exclusion
  (no unblocked direct ``A \to Y`` path or direct ``A \times M`` interaction),
  correctly specified additive Gaussian or logistic nuisance models, and
  strong overlap: ``\mathrm{gaussian\_ratio\_index} < 0.75`` (well below 1)
  for continuous ``A``, and moderate propensity and mediator separation without
  probability or ratio clipping for binary ``A``. When ``W \times M`` or
  ``M^2`` outcome nonlinearities are absent or captured, `:onestep` remains
  calibrated under additive Gaussian errors.
- **Linear product (`estimator = :linear_product`).** Preferred for a
  continuous mediator and outcome when the two conditional means are additive
  linear and overlap is weak (for example, ``\mathrm{gaussian\_ratio\_index} \ge 1``
  or steep propensity/mediator separation) or when mediator errors are skewed
  (where `:onestep` Gaussian density-ratio weights frequently clip or lose
  second-moment integrability).
- **Failure under heterogeneity and exclusion violations.** Interaction
  heterogeneity of the form ``W \times A + W \times M`` breaks both
  estimators because the additive working models misspecify conditional
  expectations and derivatives. A direct ``A \times M`` exclusion violation
  means both estimators target Pearl's front-door functional rather than the
  causal ATE or average causal derivative.
- **Degenerate scores (`:degenerate_score`).** When the centred influence
  curve is constant or numerically indistinguishable from zero relative to the
  outcome scale (such as a constant outcome or collinear fits), both
  `:onestep` and `:linear_product` report `inference_status = :degenerate_score`
  and withhold ordinary standard errors and intervals (`NaN`). The guard is
  scale-relative so rescaling outcome units preserves ordinary inference for
  genuinely non-degenerate effects.

[`run_proximal_gformula`](@ref) fits a linear outcome bridge using treatment
and outcome proxies. The proxies need the required exclusion relationships,
a suitable bridge, and sufficient information about hidden confounding for
identification. The package uses a regression-based reference estimator
and a stacked sandwich. In a weak-proxy design the bridge coefficient can
be unstable even if the sample moment equations admit a solution.
[Tchetgen Tchetgen et al. (2024)](https://doi.org/10.1214/23-STS911)

## Sensitivity to the identification assumptions

[`marginal_sensitivity_bounds`](@ref) reports a pooled-quantile outer
approximation under a specified limit on the hidden-to-nominal treatment
odds ratio. Sharp conditional bounds require correctly modelled conditional
outcome quantiles. The vector method can report pointwise large-sample
intervals when propensities are supplied as known and the quantile fit
introduces no unaccounted sampling variance. The DataFrame convenience
method fits the propensity and reports point bounds.
[Dorn & Guo (2023)](https://doi.org/10.1080/01621459.2022.2069572)
and [Imbens & Manski (2004)](https://doi.org/10.1111/j.1468-0262.2004.00555.x)

For matched pairs, [`rosenbaum_gamma_bounds`](@ref) varies the maximum
within-pair treatment odds ratio and returns normal approximations to
one-sided signed-rank test bounds. [Rosenbaum (2002)](https://doi.org/10.1007/978-1-4757-3692-2)
For a bounded outcome, [`manski_bounds`](@ref) uses the specified potential
outcome support to determine worst-case ATE bounds. Use scientific bounds
on the outcome scale when they are available. Observed extrema alone do not
establish that unseen potential outcomes lie inside the same range.
[Manski (2003)](https://doi.org/10.1007/b97478)
