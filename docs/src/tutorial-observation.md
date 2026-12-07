# Estimate effects with incomplete or irregular follow-up

```@meta
CurrentModule = CausalTargeted
```

Observation determines which outcomes enter an analysis and when they are
measured. This page follows the CausalDynamics examples of
[selection](https://simonab.github.io/CausalDynamics.jl/dev/tutorial-selection/)
and [irregular follow-up](https://simonab.github.io/CausalDynamics.jl/dev/tutorial-transitions/).
The first example estimates a treatment contrast; the second constructs a
transition plan and inspects its meaning before fitting.

## Retain the enrolled population

Consider the mean health difference under treatment `"1"` versus `"0"` among
all enrolled animals. Baseline condition `W` affects treatment `A`, health `Y`
and whether health is observed. Treatment also affects observation `S`.
Every enrolled animal has observed `A,W`; an unobserved health score remains
`missing`. This differs from receiving a dataset containing only examined animals.

```@example observation-tutorial
using CausalDynamics, CausalTargeted, DAGMakie, DataFrames, StableRNGs
nothing # hide
```

```@example observation-tutorial
study = @dag begin
    W → A
    W → Y
    A → Y
    A → S
    W → S
    exposure = A
    outcome = Y
end
(; graph, id_to_idx) = derive_graph(study)
g = graph
names = Dict(index => Symbol(id.value) for (id, index) in id_to_idx)
certificate = certify_selection(g, names, :A, :Y, [:S];
    adjustment = [:W])
@assert certificate.recoverable
rng = StableRNG(202612)
n = 320
W = randn(rng, n)
p_treatment = 1.0 ./ (1.0 .+ exp.(-0.6 .* W))
A = Int.(rand(rng, n) .< p_treatment)
health = 1.0 .+ 1.2 .* A .+ 0.8 .* W .+ 0.3 .* randn(rng, n)
p_observed = 1.0 ./ (1.0 .+ exp.(-(-0.2 .+ 1.1 .* W .+ 0.5 .* A)))
observed = rand(rng, n) .< p_observed
Y = Union{Missing, Float64}[observed[i] ? health[i] : missing for i in 1:n]
data = DataFrame(W = W, A = string.(A), Y = Y)
(n_enrolled = nrow(data), n_observed = count(observed))
```

The synthetic treatment effect is 1.2 health-score units. Observation depends
on recorded treatment and condition, not on the remaining outcome noise. This
is a design assumption made true by the simulator, rather than a property a
missingness test establishes in a field study. See [Hernán, Hernández-Díaz &
Robins (2004)](https://doi.org/10.1097/01.ede.0000135174.63482.43).

## Fit and interpret the selection-adjusted contrast

The planner carries condition into the adjustment columns and requests inverse
probability of observation weighting (`:ipcw`, the package's censoring-weight
terminology). Observed outcomes are weighted using their estimated probability
of observation. The supported augmented estimator also uses outcome regression;
its uncertainty calculation accounts for the observation process through its
influence-function correction. See the [missingness guide](missingness.md)
for the implementation's supported routes and limits.

```@example observation-tutorial
plan = plan_selection_estimation(:A, :Y, propertynames(data), certificate;
    data, min_n = 20)
@assert plan.handle_missing == :ipcw && plan.baseline == [:W]
@assert plan.weight_truncation == false
result = run_estimation_plan(data, plan;
    arm_hi = "1", arm_ref = "0", levels = ["0", "1"], folds = 3,
    learners_outcome = (:glm, :mean), rng = StableRNG(11))
@assert result.inference_status == :available
@assert all(isfinite, (result.estimate, result.se, result.lower, result.upper))
(estimate = result.estimate, interval = (result.lower, result.upper), truth = 1.2)
```

Compare the estimate with 1.2, rather than expecting exact equality in one
sample. The interval describes sampling uncertainty under the estimator's
conditions; it excludes uncertainty about whether the proposed graph is correct.
A recoverable certificate does not establish adequate observation probabilities
or nuisance-model performance. The uncapped route preserves the supported
ordinary influence-function calculation but can be unstable when observations
are rare in relevant strata. Inspect overlap before interpreting precision.

If health itself affects examination after conditioning on `A,W`, the graph
changes and this justification fails. If unexamined animals were deleted from
the table, the enrolment and observation information required here is also lost.

## Plan an irregular transition analysis

Suppose treatment at an earlier visit is related to health at the next observed
visit, with visit intervals of different lengths. The following small table is
for inspecting a plan, not estimating an effect from three transitions.

```@example transition-plan-tutorial
using CausalDynamics, CausalTargeted, DataFrames
visits = DataFrame(
    animal = ["A", "A", "A", "B", "B"], day = [0, 1, 4, 0, 2],
    a = ["0", "1", "0", "1", "0"], w = [0.2, 0.3, 0.4, -0.2, -0.1],
    y = [2.0, 3.0, 4.0, 1.0, 2.5])
spec = TransitionPanelSpec(id_col = :animal, time_col = :day,
    state_cols = [:a, :w, :y])
dag = TemporalDAGSpec([:w, :a, :y], [
    (:w, :a, 0), (:w, :y, 1), (:a, :y, 1)])
transition_plan = plan_transition_estimation(spec, visits;
    dag, treatment = :a, outcome = :y, lag = 1, engine = :discrete_lmtp)
@assert transition_plan.treatment == :a_prev
@assert transition_plan.outcome == :y
@assert transition_plan.cluster_col == :id
@assert :w_prev in transition_plan.adjustment_columns
(treatment = transition_plan.treatment, outcome = transition_plan.outcome,
    adjustment = transition_plan.adjustment_columns,
    duration = transition_plan.dt_col, transitions = transition_plan.data)
```

Here `lag = 1` connects adjacent represented occasions. It does not assert
that every interval lasts one day. The plan retains `delta_t` and unit
clustering; inspect `adjustment_columns` and the transformed table before
execution. The assumed graph treats earlier `w` as sufficient to adjust the
exposure–outcome relation. It omits health-dependent treatment and visiting;
those omissions need scientific justification in an application.

Clustering accounts for dependent contributions from the same animal. It does
not correct time-varying confounding, informative visit timing or unequal
representation of animals with more visits. Nor does adding duration as a
covariate define a common-day outcome. For a sustained policy over a treatment
history, consider [sequential LMTP](getting-started.md#4.-Sequential-LMTP)
under its longitudinal assumptions [Díaz et al. (2023)](https://doi.org/10.1080/01621459.2021.1955691).
The [planning reference](api/planning_plotting.md) specifies available transition
engines, duration adjustments and offsets.

## Inspect the represented temporal graph

For the transition example, CausalWorkbench can open an exact unrolling of
`dag`. Here the represented occasions are the two endpoints of a transition,
not a reconstruction of the irregular calendar visits.

```julia
using CausalWorkbench, Bonito
unrolled = unroll_temporal_dag(dag, 1)
server = dag_studio(unrolled)
# After inspecting the graph:
close(server)
```

The exact-unrolling adapter retains the supplied nodes and edges without
inventing mechanisms. To inspect another horizon, supply an explicit
`horizon_builder` that returns the intended unrolling. See the
[workbench session guide](https://simonab.github.io/CausalWorkbench.jl/dev/guide/).

For the selection example, keep the incomplete table in the selection-adjusted
estimator. Studio's numeric data binding refuses missing values; deleting
incomplete rows to satisfy it would change the observation problem.
