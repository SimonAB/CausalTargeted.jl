# Treatment policies with event-time outcomes

```@meta
CurrentModule = CausalTargeted
```

## Survival and cumulative incidence

Suppose a monitoring study records an adverse event, another event that
permanently precludes it, and withdrawal from observation. The probability of
the adverse event by a particular visit includes the effect of a treatment
policy on both event processes. Use [`CompetingRiskSurvivalPolicy`](@ref) for
that cumulative incidence. Use [`SurvivalPolicy`](@ref) with an event-free
indicator to estimate the probability of remaining event-free at the horizon.
Withdrawal has its own right-censoring indicator. [Díaz, Hoffman & Hejazi (2024)](https://doi.org/10.1007/s10985-023-09606-7)
derive identification and an efficient influence function for the competing-risk target.

The following simulation has one visit and randomised treatment. Under an
intervention assigning everyone treatment `"1"`, the primary event probability
is 0.20 and the competing event probability is 0.20. Among controls these
probabilities are 0.35 and 0.10. A separate censoring mechanism hides event
status before ascertainment. The zeros in censored event columns encode no
observed event at that visit. The censoring indicator separates these rows from
observed event-free rows.

```@example eventtime
using CausalTargeted, DataFrames, StableRNGs

rng = StableRNG(72)
n = 1000
treated = rand(rng, n) .< 0.5
draw = rand(rng, n)
censored = rand(rng, n) .< 0.10
p_primary = ifelse.(treated, 0.20, 0.35)
p_competing = ifelse.(treated, 0.20, 0.10)
panel = DataFrame(
    A = ifelse.(treated, "1", "0"),
    E = .!censored .& (draw .< p_primary),
    D = .!censored .& (p_primary .<= draw) .& (draw .< p_primary .+ p_competing),
    C = censored,
)

assign_treatment = discrete_recode_policy(Dict("0" => "1"); levels = ["0", "1"])
policy = CompetingRiskSurvivalPolicy([:A], [:E], [:D], Symbol[];
    policies = assign_treatment, censor = [:C])
cif = run_survival_lmtp(panel, policy;
    learners = (:glm, :mean), folds = 2, weight_truncation = false,
    rng = StableRNG(73))
(oracle = 0.20, estimate = cif.estimate,
 interval = (cif.ci_lower, cif.ci_upper), status = cif.inference_status)
```

For multiple visits, supply one treatment column and one column per event type
for each visit. Each row represents one subject. Write the history in
measurement order, using `time_vary[t]` for covariates observed before
`treatments[t]`. The implementation accumulates incident events and carries
the first event forward. It fits censoring probabilities among subjects who
enter the interval still at risk and uses products of these probabilities in
the cross-fitted one-step score. The data must encode survival or event
indicators consistently across occasions and contain usable histories in the
at-risk sets. General missing-data preparation is a separate step.

The estimate requires consistency, sequential exchangeability for treatment
and censoring, and support for the intervention under those histories.
Ordinary score-based intervals also require suitable nuisance fits and
independent subjects. Because survival and cumulative-incidence targets are
probabilities in ``[0, 1]``, `run_survival_lmtp` reports delta-method Wald
intervals on the logit scale (falling back to linear bounds clipped to
``[0, 1]`` outside ``(0, 1)``), which avoids boundary asymmetry when incidence
is low under heavy censoring. Under substantial censoring, prefer the default
`folds = recommend_folds(n)` (5 for ``n \ge 120``) over coarse 2-fold
cross-fitting so the time-varying treatment and censoring fits retain larger
at-risk training sets. Inspect `inference_status` before using a reported
interval. Finite treatment weight caps and ordinary quantile-clamped
`ShiftPolicy` survival fits withhold intervals. The default point estimates
can be compared with uncapped estimates to assess sensitivity to weight caps.

## Mixed treatments with a terminal outcome

For a terminal outcome observed after repeated decisions, pass a
[`SequentialPolicy`](@ref) or call [`run_sequential_lmtp`](@ref) directly.
A continuous shift followed by a categorical recode requires one policy per
occasion. The package fits Gaussian conditional density ratios for the
continuous occasions and classifier-based ratios for the categorical
occasions. They multiply along the observed history in the one-step score.
The code specialises the sequential construction in [Díaz et al. (2023)](https://doi.org/10.1080/01621459.2021.1955691)
to these nuisance models. Inspect `ratio_diagnostics` for the individual
and cumulative ratios. For ordinary mixed-policy influence-based inference,
use an unclamped additive shift with prespecified units and set
`weight_truncation=false`. At full quantile endpoints (`lower_q=0.0`,
`upper_q=1.0`), the sequential additive step shifts without clamping to the
sample extrema. `scale="raw"` measures the shift in the exposure's units.

For continuous sequential shifts, Wald EIF confidence intervals are well
calibrated when per-step shifts stay at or below ``0.5\text{–}0.7`` SD
(``\mathrm{ESS}/n \ge 0.4``, ``n \ge 600``, ``\mathrm{folds} = 3\text{–}5``).
At ``1.0`` SD per step or above (``\mathrm{ESS}/n < 0.2``), heavy-tailed
density-ratio products cause plug-in Wald SEs to run roughly 3–11% low at
``n \le 600`` even under oracle nuisances. Intervals are withheld (`NaN` SE and
limits) when hard quantile clamping changes the shifted values
(`inference_status = :unsupported_continuous_policy`) or when weight truncation
is active (`inference_status = :truncated_weights`).

With categorical recodes at every visit, the default ratio cap still permits
a point estimate. The result reports `:truncated_weights` and withholds the
ordinary interval, even if no fitted ratio reaches the cap. Setting
`weight_truncation=false` removes the cap. Check support before using the
uncapped estimate. A successful all-categorical fit reports `:ok`, while
`:positivity_violation` flags a policy that requires an unobserved category.

For data sampled from a continuous-time system, [`plan_path_estimation`](@ref)
records a path certificate, the observation schedule and an explicit
recoverability assumption. A ready plan permits [`execute_path_plan`](@ref) to
fit a scalar LMTP or contrast on the supplied table. The user must justify the
link between the path intervention and the recorded columns, including the
conditions under which inter-visit feedback and unresolved trajectories can
be ignored or reconstructed. See the [observation tutorial](tutorial-observation.md)
for study designs where the observations themselves are incomplete.
