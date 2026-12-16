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

The implementation uses equal-weight clusters, a pooled logistic product
model for the observed joint assignments, and a cluster-level sandwich
with a Student reference distribution. It requires independent clusters,
no interference between clusters, conditional exchangeability of the
assignment vector and adequate joint support. Even moderate marginal
overlap can hide severe joint overlap problems in large groups. The
product model assumes assignments are conditionally independent given
the supplied covariates.

## Alternative designs for hidden confounding

[`run_iv_estimator`](@ref) fits linear two-stage least squares with a
heteroskedasticity-robust variance and reports a first-stage diagnostic.
For a binary instrument and treatment, the complier interpretation requires
relevance, independence, exclusion and monotonicity. Conventional Wald
intervals can be unreliable with weak instruments. [Angrist, Imbens & Rubin (1996)](https://doi.org/10.1080/01621459.1996.10476902)

[`run_frontdoor_estimator`](@ref) uses a single mediator satisfying Pearl’s
front-door criterion given the specified covariates. It uses parametric
linear or logistic nuisance models, with Gaussian quadrature where needed.
Binary treatment gives a treatment contrast. Continuous treatment gives a
model-based average derivative, which measures local response rather than a
finite exposure shift. Large density ratios are capped by the implementation.
[Pearl (1995)](https://doi.org/10.1093/biomet/82.4.669)
and [Fulcher et al. (2020), Theorem 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC7845925/)
give the identification and the influence-function construction for the
binary treatment contrast under the front-door conditions.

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
