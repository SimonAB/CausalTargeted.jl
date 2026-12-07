# Getting started

```@meta
CurrentModule = CausalTargeted
```

CausalTargeted estimates LMTP and related interventional targets once
[CausalDynamics.jl](https://github.com/SimonAB/CausalDynamics.jl) has supplied a
graph and adjustment set. The walk-throughs below run end to end in Documenter
(synthetic data, small folds) so you can copy the pattern onto cohort tables.

Install from General, or develop a local clone:

```julia
using Pkg
Pkg.add("CausalTargeted")  # resolves CausalDynamics from General
# Pkg.develop(path="<path-to-local-clone>")  # e.g. after git clone
```

Load plotting backends when you want figures:

```julia
using CausalTargeted, CausalDynamics, Graphs, DAGMakie, CairoMakie
```

Mediation examples additionally need `using CausalMediation`.

Each walk-through below plots DAGs in the style of Cinelli, Forney & Pearl
(2024, [SMR](https://doi.org/10.1177/00491241221099552)): a **good-control
triangle** (`dagplot_confounding`) for total-effect identification, a **full
mediation DAG** (with `M` on causal paths) for mediation identification, then
the **estimand path** (`dagplot_chain` or `dagplot_mediation`) with
[`structural_edge_labels`](https://simonab.github.io/DAGMakie.jl/dev/) on edges where needed.
Custom `dagplot` layouts use [`edge_routing`](https://simonab.github.io/DAGMakie.jl/dev/) /
[`CurvedEdge`](https://simonab.github.io/DAGMakie.jl/dev/) on skip chords (see CausalMediation
[Getting started](https://simonab.github.io/CausalMediation.jl/dev/getting-started/)).

Papers implemented in each section are named at the section opening; the full
map is in [Methods](methods.md) and [References](references.md).

## Reading these examples

For one analysis developed from the scientific question to its interpretation,
begin with the [continuous exposure shift](tutorial-policy.md). This page is a collection
of worked examples for consulting as the design or estimand changes. Each named
example starts a separate analysis; variables reused between examples do not
represent one continuing cohort.

```@contents
Pages = ["getting-started.md"]
Depth = 2
```

## 1. Identify, then estimate a δ-grid (LMTP)

Implements continuous MTP / LMTP point-treatment grids of Díaz et al. (2023,
[JASA](https://doi.org/10.1080/01621459.2021.1955691)), with stochastic-shift
roots in Díaz & van der Laan (2012,
[Biometrics](https://doi.org/10.1111/j.1541-0420.2011.01685.x)). R companion:
Williams & Díaz (2023, [Observational Studies](https://muse.jhu.edu/article/883479)).

**Graph.** Baseline confounding of a continuous exposure (`W → A → Y`, `W → Y`).

```@example lmtp-walk
using CausalTargeted, CausalDynamics, Graphs, StableRNGs

g = DiGraph(3)
add_edge!(g, 1, 2)  # W → A
add_edge!(g, 1, 3)  # W → Y
add_edge!(g, 2, 3)  # A → Y
names = Dict(1 => :W, 2 => :A, 3 => :Y)

id = identify(g, TotalEffectQuery(:A, :Y); node_names = names)
id.identifiable, id.adjustment, id.strategy
```

**Graph (identification).** Good-control triangle: `W` is adjusted; paths carry no estimates.

```@example lmtp-walk
using DAGMakie, CairoMakie

fig, _, _ = dagplot_confounding(["W", "A", "Y"];
    color_by = :adjustment,
    exposure = 2,
    outcome = 3,
    adjustment = Set([1]),  # good control W (Cinelli et al. 2024)
    title = "Good control W (identification)",
)
fig
```

**Data and defaults.** `recommend_run_options` picks folds and learners for the
sample size; pass the kwargs into `run_lmtp_grid`.

```@example lmtp-walk
df, truth = simulate_linear_mtp(200; rng = StableRNG(1))
opts = recommend_run_options(size(df, 1); engine = :lmtp)
δ = collect(-1.0:0.25:1.0)  # z-scale grid; default_deltas() uses -2:0.1:2

grid = run_lmtp_grid(
    df, :A, :Y;
    baseline = [:W],
    deltas = δ,
    folds = opts.folds,
    learners_outcome = opts.learners_outcome,
    learners_trt = opts.learners_trt,
    parallel = false,
    positivity = opts.positivity,
    simultaneous = false,
    rng = StableRNG(2),
)
grid[:, [:delta, :est, :se]]
```

**Certificate.** Attach identification provenance before archiving results:

```@example lmtp-walk
estimand = estimand_from_query(TotalEffectQuery(:A, :Y), [:W])
cert = identification_certificate(id, :A, :Y; adjustment = [:W])
meta = build_run_metadata(estimand, cert; folds = 2)
meta.certificate.result.identifiable
```

**Graph (total effect).** Estimand path `A → Y` only (confounder omitted from the TE diagram).

```@example lmtp-walk
using Graphs: edges, src, dst

δ_show = 0.5
te = only(grid[abs.(grid.delta .- δ_show) .< 1e-8, :est])
g_te, _ = chain_graph(["A", "Y"])
fig, _, _ = dagplot_chain(["A", "Y"];
    elabels = structural_edge_labels(g_te, ["TE\n$(round(te; digits = 2))"]),
    elabels_fontsize = 13,
    elabels_distance = 14,
    elabels_rotation = 0,
    title = "Total effect (δ = $δ_show)",
)
fig
```

**Figure.** MTP point estimates (`plot_mtp_curve` needs CairoMakie). The default capped-weight fit reports
unavailable inferential limits, so this example draws no uncertainty band:

```@example lmtp-walk-fig
using CausalTargeted, CairoMakie, StableRNGs

df, _ = simulate_linear_mtp(200; rng = StableRNG(3))
δ = collect(-1.0:0.2:1.0)
grid = run_lmtp_grid(
    df, :A, :Y;
    baseline = [:W], deltas = δ,
    folds = 2, parallel = false, simultaneous = false, rng = StableRNG(4),
)
fig, ax = plot_mtp_curve(grid; title = "LMTP δ-grid (synthetic)")
fig
```

Further detail: [Methods — LMTP](methods.md) · [Small-*n* checklist](small_n.md).

For an unclamped, constant additive Gaussian shift, the direct contrast helper also offers an uncapped ratio route
with EIF-based uncertainty. This route requires `density_ratio=:gaussian` and the same constant additive shift
for both policy vectors:

```@example lmtp-uncapped
using CausalTargeted, StableRNGs

data, _ = simulate_linear_mtp(300; rng = StableRNG(14))
a0 = copy(data.A)
a1 = data.A .+ 0.5
fit = lmtp_tmle_contrast(
    data, :A, :Y, [:W], a1, a0, 3, StableRNG(15);
    density_ratio = :gaussian,
    weight_truncation = false,
)
(fit.estimate, fit.se, fit.inference_status)
```

The default keeps capped point estimates but marks their ordinary EIF intervals unavailable. The uncapped route
removes the package-level ratio cap; learner-specific probability guards can still apply. Clamped policies and
attenuated targeting do not acquire ordinary EIF coverage merely by returning finite numbers.

## 2. Typed plan (`execute_estimand`)

When you already hold an `IdentificationResult`, `plan_mtp` / `execute_estimand`
keep the certificate on the estimation path:

```@example plan-walk
using CausalTargeted, CausalDynamics, Graphs, StableRNGs

g = DiGraph(3)
add_edge!(g, 1, 2); add_edge!(g, 1, 3); add_edge!(g, 2, 3)
id = identify(g, TotalEffectQuery(:A, :Y); node_names = Dict(1 => :W, 2 => :A, 3 => :Y))

df, _ = simulate_linear_mtp(180; rng = StableRNG(5))
estimand = estimand_from_query(TotalEffectQuery(:A, :Y), [:W])
plan = plan_mtp(estimand, df; id_result = id, deltas = [0.5], folds = 2)
grid = execute_estimand(
    plan.estimand, df;
    id_result = id,
    deltas = [0.5],
    folds = 2,
    parallel = false,
    rng = StableRNG(6),
)
only(grid.est), plan.certificate.result.strategy
```

**Graph (identification).**

```@example plan-walk
using DAGMakie, CairoMakie

fig, _, _ = dagplot_confounding(["W", "A", "Y"];
    color_by = :adjustment,
    exposure = 2,
    outcome = 3,
    adjustment = Set([1]),
    title = "Good control W (identification)",
)
fig
```

**Graph (total effect).**

```@example plan-walk
using Graphs: edges, src, dst

te = only(grid.est)
g_te, _ = chain_graph(["A", "Y"])
fig, _, _ = dagplot_chain(["A", "Y"];
    elabels = structural_edge_labels(g_te, ["TE\n$(round(te; digits = 2))"]),
    elabels_fontsize = 13,
    elabels_distance = 14,
    elabels_rotation = 0,
    title = "Typed plan TE (δ = 0.5)",
)
fig
```

## 3. Interventional mediation (CausalMediation)

Implements interventional / stochastic mediation contrasts of Díaz & Hejazi
(2020, [JRSS-B](https://doi.org/10.1111/rssb.12362)), Hejazi et al. (2023,
[Biostatistics](https://doi.org/10.1093/biostatistics/kxac002)), and Liu et al.
(2024, [arXiv:2408.14620](https://arxiv.org/abs/2408.14620)). Estimation lives in
[CausalMediation.jl](https://github.com/SimonAB/CausalMediation.jl); CausalTargeted
supplies nuisances and optional façades once the weak dependency is loaded.

```@example mediation-walk
using CausalMediation, CausalTargeted, CausalDynamics, Graphs, StableRNGs

g = DiGraph(4)
add_edge!(g, 1, 2); add_edge!(g, 1, 3); add_edge!(g, 1, 4)
add_edge!(g, 2, 3); add_edge!(g, 2, 4); add_edge!(g, 3, 4)
names = Dict(1 => :W, 2 => :A, 3 => :M, 4 => :Y)

id = identify(
    g, MediationQuery(:A, :Y, [:M]; effect_kind = :interventional);
    node_names = names,
)
spec = spec_from_identification(id)

df, _ = simulate_continuous_mtp_mediation(200; rng = StableRNG(7))
res = run_mediation(
    spec, df;
    deltas = [0.5],
    folds = 2,
    n_mc = 16,
    estimator = :onestep,
    learners = DEFAULT_SL_LEARNERS,
    parallel = false,
    rng = StableRNG(8),
)
d = decompose(res)
d
```

**Graph (identification).** Full mediation DAG; adjust `W` only (`M` is a mediator, not a good control).

```@example mediation-walk
using DAGMakie, CairoMakie

g_id = DiGraph(4)
add_edge!(g_id, 1, 2); add_edge!(g_id, 1, 3); add_edge!(g_id, 1, 4)
add_edge!(g_id, 2, 3); add_edge!(g_id, 2, 4); add_edge!(g_id, 3, 4)
layout_id = [
    Point2f(0.0, 0.0), Point2f(1.2, 0.0), Point2f(2.4, 1.0), Point2f(3.6, 0.0),
]
fig, _, _ = dagplot(g_id;
    layout = layout_id,
    labels = ["W", "A", "M", "Y"],
    color_by = :adjustment,
    exposure = 2,
    outcome = 4,
    adjustment = Set([1]),
    edge_routing = Dict(
        (1, 4) => CurvedEdge(bow = 0.18, side = :right),
        (1, 3) => CurvedEdge(bow = 0.12),
    ),
    title = "Good control W (mediation DAG)",
)
fig
```

**Graph (mediation paths).** Direct and indirect routes with `W` omitted (already adjusted).

```@example mediation-walk
fig, _, _ = dagplot_mediation(["A", "M", "Y"];
    title = "Mediation paths (A → M → Y, A → Y)",
)
fig
```

**Graph (direct and indirect contrasts).** Aggregate contrast labels summarise
the decomposition; they are not structural edge coefficients. Direct effect on `A → Y`, indirect via `A → M` (δ = 0.5).

```@example mediation-walk
using Graphs: edges, src, dst

g_med, _ = mediation_graph(["A", "M", "Y"])
elookup = Dict(
    (1, 3) => "Direct\n$(round(d.nde; digits = 2))",
    (1, 2) => "Indirect\n$(round(d.nie; digits = 2))",
)
fig, _, _ = dagplot_mediation(["A", "M", "Y"];
    elabels = structural_edge_labels(g_med, [
        get(elookup, (src(e), dst(e)), "") for e in edges(g_med)
    ]),
    elabels_fontsize = 13,
    elabels_distance = 14,
    elabels_rotation = 0,
    title = "Interventional mediation (δ = 0.5)",
)
fig
```

More mediation patterns (factor `A`, `moc`, nested MC): CausalMediation
[Getting started](https://simonab.github.io/CausalMediation.jl/dev/getting-started/).

## 4. Sequential LMTP

Implements the longitudinal MTP identification and sequential regression /
TMLE strategy of Díaz et al. (2023,
[JASA](https://doi.org/10.1080/01621459.2021.1955691)).

Two time points with a time-varying covariate (`L1` between `A1` and `A2`):

```@example sequential-walk
using CausalTargeted, CausalDynamics, StableRNGs, DataFrames

rng = StableRNG(9)
n = 80
W = randn(rng, n)
A1 = 0.5 .* W .+ randn(rng, n)
L1 = 0.3 .* A1 .+ randn(rng, n)
A2 = 0.4 .* L1 .+ 0.2 .* W .+ randn(rng, n)
Y = 0.5 .* A2 .+ 0.3 .* A1 .+ 0.2 .* W .+ randn(rng, n)
df = DataFrame(W = W, A1 = A1, L1 = L1, A2 = A2, Y = Y)

res = run_sequential_lmtp(
    df, [:A1, :A2], :Y;
    baseline = [:W],
    time_vary = [Symbol[], [:L1]],
    delta = 0.5,
    folds = 2,
    learners = SMALL_N_SL_LEARNERS,
    rng = rng,
)
res.estimate, res.times
```

With a temporal DAG in CausalDynamics, attach a certificate before estimating.
The compact `TemporalDAGSpec(variables, edges)` form remains valid (default
`PointwiseSupport`). Declare
`TemporalNodeSpec(...; temporal_support = FromOnsetSupport(onset))` when an
attribute should not unroll per time
(see CausalDynamics [#29](https://github.com/SimonAB/CausalDynamics.jl/issues/29)).
Support fixes node count; optional occasion / enduring character is a separate
`ReferentSpec` declaration and never selects how many nodes appear.

```@example sequential-walk
using CausalDynamics: TemporalDAGSpec, LaggedEdge, unroll_temporal_dag, TemporalEffectQuery

spec = TemporalDAGSpec([:w, :a, :l, :y], [
    LaggedEdge(:w, :a, 0),
    LaggedEdge(:a, :l, 0),
    LaggedEdge(:l, :a, 1),
    LaggedEdge(:a, :y, 0),
    LaggedEdge(:a, :y, 1),  # A₁ → Y (matches synthetic DGP)
    LaggedEdge(:w, :y, 0),
])
u = unroll_temporal_dag(spec, 2)
tq = TemporalEffectQuery(:a, :y, 1, 2)
cert = sequential_identification_certificate(u, tq)
cert.result.strategy, cert.temporal_lags
```

**Graph (identification).** Two-period unrolling; `w[1]` is the good control (baseline `W`).

```@example sequential-walk
using DAGMakie, CairoMakie
using CausalDynamics: temporal_node

w1 = temporal_node(u, :w, 1)
a2 = temporal_node(u, :a, 2)
y2 = temporal_node(u, :y, 2)
fig, _, _ = dagplot_temporal(u;
    dx = 2.4,
    dy = 1.7,
    figure_size = (720, 420),
    color_by = :adjustment,
    exposure = a2,
    outcome = y2,
    adjustment = Set([w1]),
    title = "Good control w[1] (identification)",
)
fig
```

**Graph (total effect).** Estimand path for terminal `Y` (confounder omitted); LMTP shifts both `A₁` and `A₂`.

```@example sequential-walk
using Graphs: edges, src, dst

g_te = DiGraph(4)
add_edge!(g_te, 1, 2)  # A₁ → L₁
add_edge!(g_te, 2, 3)  # L₁ → A₂
add_edge!(g_te, 1, 4)  # A₁ → Y
add_edge!(g_te, 3, 4)  # A₂ → Y
layout = [Point2f(0, 0), Point2f(1.1, 0), Point2f(2.2, 0), Point2f(2.2, -1.3)]
te_lbl = "TE\n$(round(res.estimate; digits = 2))"
elookup = Dict((3, 4) => te_lbl)
fig, _, _ = dagplot(g_te;
    layout = layout,
    labels = ["A₁", "L₁", "A₂", "Y"],
    edge_routing = Dict((1, 4) => CurvedEdge(bow = 0.16, side = :left)),
    elabels = structural_edge_labels(g_te, [
        get(elookup, (src(e), dst(e)), "") for e in edges(g_te)
    ]),
    elabels_fontsize = 13,
    elabels_distance = 14,
    elabels_rotation = 0,
    title = "Sequential LMTP (δ = 0.5 on A₁, A₂)",
)
fig
```

## 5. Missing outcome (Observable policies)

Structural missingness claims live in CausalDynamics; estimators consume
Observable policies via `handle_missing`:

```@example missing-walk
using CausalTargeted, StableRNGs

df, _ = CausalTargeted.simulate_missing_outcome_mtp(200; rng = StableRNG(10))

grid_drop = run_lmtp_grid(
    df, :A, :Y;
    baseline = [:W], deltas = [0.5],
    folds = 2, parallel = false,
    handle_missing = :drop,
    rng = StableRNG(11),
)
grid_ipcw = run_lmtp_grid(
    df, :A, :Y;
    baseline = [:W], deltas = [0.5],
    folds = 2, parallel = false,
    handle_missing = :ipcw,
    rng = StableRNG(11),
)

(
    drop = only(grid_drop.est),
    ipcw = only(grid_ipcw.est),
    strategy_drop = missingness_metadata(grid_drop).strategy,
    strategy_ipcw = missingness_metadata(grid_ipcw).strategy,
)
```

**Graph (identification).** Good-control triangle (same backdoor pattern as §1).

```@example missing-walk
using DAGMakie, CairoMakie

fig, _, _ = dagplot_confounding(["W", "A", "Y"];
    color_by = :adjustment,
    exposure = 2,
    outcome = 3,
    adjustment = Set([1]),
    title = "MAR outcome — good control W",
)
fig
```

**Graph (total effect).** IPCW TE at δ = 0.5 on `A → Y`.

```@example missing-walk
using Graphs: edges, src, dst

te = only(grid_ipcw.est)
g_te, _ = chain_graph(["A", "Y"])
fig, _, _ = dagplot_chain(["A", "Y"];
    elabels = structural_edge_labels(g_te, ["TE\n$(round(te; digits = 2))"]),
    elabels_fontsize = 13,
    elabels_distance = 14,
    elabels_rotation = 0,
    title = "IPCW TE (δ = 0.5)",
)
fig
```

Under MAR ``Y``, `:drop` and `:ipcw` need not coincide. See [Missingness](missingness.md).

## 6. Positivity and sensitivity audit

Before interpreting a δ-curve, inspect positivity and optional omitted-confounder
sensitivity:

```@example audit-walk
using CausalTargeted, StableRNGs

df, _ = simulate_linear_mtp(200; rng = StableRNG(12))
δ = collect(-1.0:0.25:1.0)
grid = run_lmtp_grid(
    df, :A, :Y;
    baseline = [:W], deltas = δ,
    folds = 2, parallel = false, positivity = true, rng = StableRNG(13),
)

te = grid.est[1]
se = grid.se[1]
rep = positivity_report(df, :A; deltas = grid.delta)
sens = sensitivity_report(te, se; n = size(df, 1))

(
    n_weak = count(==("weak_support"), string.(rep.support_status)),
    n_sens_rows = size(sens, 1),
    n_delta = size(grid, 1),
)
```

**Graph (identification).**

```@example audit-walk
using DAGMakie, CairoMakie

fig, _, _ = dagplot_confounding(["W", "A", "Y"];
    color_by = :adjustment,
    exposure = 2,
    outcome = 3,
    adjustment = Set([1]),
    title = "Positivity audit — good control W",
)
fig
```

**Graph (total effect).** TE at the first δ in the audit grid.

```@example audit-walk
using Graphs: edges, src, dst

δ₀ = grid.delta[1]
g_te, _ = chain_graph(["A", "Y"])
fig, _, _ = dagplot_chain(["A", "Y"];
    elabels = structural_edge_labels(g_te, ["TE\n$(round(te; digits = 2))"]),
    elabels_fontsize = 13,
    elabels_distance = 14,
    elabels_rotation = 0,
    title = "TE at δ = $(round(δ₀; digits = 2))",
)
fig
```

## 7. G-computation plug-in (comparison)

When you want a plug-in contrast rather than the LMTP EIF path:

```@example gcomp-walk
using CausalTargeted, StableRNGs

df, truth = simulate_linear_mtp(200; rng = StableRNG(14))
res = run_gcomp(
    df, :A, :Y;
    covariates = [:W],
    folds = 2,
    learners = (:glm, :mean),
    rng = StableRNG(15),
)
res.estimate, res.se
```

**Graph (identification).**

```@example gcomp-walk
using DAGMakie, CairoMakie

fig, _, _ = dagplot_confounding(["W", "A", "Y"];
    color_by = :adjustment,
    exposure = 2,
    outcome = 3,
    adjustment = Set([1]),
    title = "G-computation — good control W",
)
fig
```

**Graph (total effect).** Plug-in contrast on `A → Y`.

```@example gcomp-walk
using Graphs: edges, src, dst

g_te, _ = chain_graph(["A", "Y"])
fig, _, _ = dagplot_chain(["A", "Y"];
    elabels = structural_edge_labels(g_te, ["TE\n$(round(res.estimate; digits = 2))"]),
    elabels_fontsize = 13,
    elabels_distance = 14,
    elabels_rotation = 0,
    title = "G-computation TE",
)
fig
```

## 8. Repeated outcomes under a static treatment

Binary point treatment with several ``Y_t`` on the same units (wide layout).
The runner returns a joint covariance so ``τ(t_3)-τ(t_2)`` is a Wald contrast,
not a pair of independent tests.

```@example msm-walk
using CausalTargeted, StableRNGs

df, truth = simulate_repeated_outcome_ate(
    200; T = 3, β_a = [0.1, 0.7, 0.9], rng = StableRNG(16),
)
res = run_repeated_outcome_msm(
    df, :A, [:Y1, :Y2, :Y3];
    baseline = [:W],
    folds = 2,
    learners = (:glm, :mean),
    rng = StableRNG(17),
)
c = msm_contrast(res, 2, 1)
(res.estimates, c.estimate, c.se)
```

**Graph (identification).** Same backdoor set for each occasion
(``W`` confounds ``A`` and every ``Y_t``).

```@example msm-walk
using CausalDynamics, Graphs, DAGMakie, CairoMakie

g = DiGraph(5)
add_edge!(g, 1, 2)
for y in 3:5
    add_edge!(g, 1, y)
    add_edge!(g, 2, y)
end
ids = identify_repeated_outcomes(
    g, :A, [:Y1, :Y2, :Y3];
    node_names = [:W, :A, :Y1, :Y2, :Y3],
)
all(r -> r.identifiable && Set(r.adjustment) == Set([:W]), ids)
```

```@example msm-walk
fig, _, _ = dagplot_confounding(["W", "A", "Y1"];
    color_by = :adjustment,
    exposure = 2,
    outcome = 3,
    adjustment = Set([1]),
    title = "Good control W (each Yₜ)",
)
fig
```

A parametric treatment×time MSM projects the same IF estimates onto a design
(for example linear time in ``τ``, or a mean model ``m(t,a)``):

```@example msm-walk
pres = run_parametric_repeated_msm(
    df, :A, [:Y1, :Y2, :Y3];
    baseline = [:W],
    design = :linear_time,
    folds = 2,
    learners = (:glm, :mean),
    rng = StableRNG(18),
)
(pres.coef_names, pres.coefficients, pres.fitted_tau)
```

## 9. Discrete and categorical treatments

Implements classification density-ratio LMTP for finite-support treatments
(Díaz et al., 2023; Williams & Díaz, 2023). Here a baseline confounder `W`
(such as host body mass) affects both assignment to a three-level treatment
(`"control"`, `"low"`, `"high"`) and an outcome `Y`. Passing
`weight_truncation = false` requests uncapped EIF inference for static arms.

```@example discrete-walk
using CausalTargeted, DataFrames, StableRNGs

rng = StableRNG(91)
n = 240
W = randn(rng, n)
u = rand(rng, n)
p_low = 1.0 ./ (1.0 .+ exp.(-0.5 .* W))
A = [u[i] < 0.35 ? "control" : (u[i] < 0.35 + 0.35 * p_low[i] ? "low" : "high") for i in 1:n]
effect_a = [a == "control" ? 0.0 : (a == "low" ? 0.6 : 1.3) for a in A]
Y = 1.0 .+ 0.5 .* W .+ effect_a .+ 0.4 .* randn(rng, n)
df_cat = DataFrame(W = W, A = A, Y = Y)

res_cat = run_discrete_lmtp_contrast(
    df_cat, :A, :Y;
    arm_hi = "high",
    arm_ref = "control",
    levels = ["control", "low", "high"],
    baseline = [:W],
    folds = 2,
    learners_outcome = SMALL_N_SL_LEARNERS,
    weight_truncation = false,
    rng = StableRNG(92),
)

(
    estimate = round(res_cat.estimate; digits = 3),
    se = round(res_cat.se; digits = 3),
    status = res_cat.inference_status,
)
```

## 10. Two-part / hurdle biological outcomes

Many ecological and parasitological outcomes are zero-inflated: an individual is
either uninfected (`infected = 0`) or infected (`infected = 1`) with a positive
intensity (`log_eggs`). `run_two_part_discrete_lmtp_contrast` estimates the
presence contrast on the full cohort and the conditional positive-only intensity
contrast among infected rows using paired arm-score covariance.

```@example hurdle-walk
using CausalTargeted, DataFrames, StableRNGs

rng = StableRNG(101)
n = 260
W = randn(rng, n)
p_trt = 1.0 ./ (1.0 .+ exp.(-0.4 .* W))
A = [rand(rng) < p_trt[i] ? "treated" : "control" for i in 1:n]
p_inf = [1.0 / (1.0 + exp(-(0.4 + 0.5 * W[i] - (A[i] == "treated" ? 0.9 : 0.0)))) for i in 1:n]
infected = [rand(rng) < p_inf[i] ? 1.0 : 0.0 for i in 1:n]
log_eggs = [
    infected[i] == 1.0 ? (2.0 + 0.4 * W[i] - (A[i] == "treated" ? 0.6 : 0.0) + 0.3 * randn(rng)) : 0.0
    for i in 1:n
]
df_hurdle = DataFrame(W = W, A = A, infected = infected, log_eggs = log_eggs)

res_h = run_two_part_discrete_lmtp_contrast(
    df_hurdle, :A;
    presence = :infected,
    intensity = :log_eggs,
    arm_hi = "treated",
    arm_ref = "control",
    levels = ["control", "treated"],
    baseline = [:W],
    folds = 2,
    learners_outcome = SMALL_N_SL_LEARNERS,
    weight_truncation = false,
    rng = StableRNG(102),
)

(
    presence_diff = round(res_h.presence.estimate; digits = 3),
    intensity_diff = round(res_h.intensity.estimate; digits = 3),
)
```

## 11. Discrete-time survival (`run_survival_lmtp`)

Implements discrete-time event-free survival estimation under a longitudinal
modified treatment policy (Díaz, Hoffman & Hejazi, 2024; competing risks
deferred). Each wave records a continuous exposure (`A1`, `A2`) and an
event-free indicator (`S1`, `S2`, where `1` means still alive).

```@example surv-walk
using CausalTargeted, DataFrames, StableRNGs

rng = StableRNG(111)
n = 220
W = randn(rng, n)
A1 = 0.4 .* W .+ randn(rng, n)
p_s1 = 1.0 ./ (1.0 .+ exp.(-(1.2 .+ 0.3 .* W .+ 0.5 .* A1)))
S1 = Float64.(rand(rng, n) .< p_s1)
A2 = 0.5 .* A1 .+ 0.3 .* W .+ randn(rng, n)
p_s2 = 1.0 ./ (1.0 .+ exp.(-(1.0 .+ 0.3 .* W .+ 0.5 .* A2)))
S2 = S1 .* Float64.(rand(rng, n) .< p_s2)
df_surv = DataFrame(W = W, A1 = A1, S1 = S1, A2 = A2, S2 = S2)

res_s0 = run_survival_lmtp(
    df_surv, [:A1, :A2], [:S1, :S2];
    baseline = [:W], delta = 0.0, folds = 2,
    learners = SMALL_N_SL_LEARNERS, rng = StableRNG(112),
)
res_s1 = run_survival_lmtp(
    df_surv, [:A1, :A2], [:S1, :S2];
    baseline = [:W], delta = 0.5, folds = 2,
    learners = SMALL_N_SL_LEARNERS, rng = StableRNG(112),
)

(
    surv_natural = round(res_s0.estimate; digits = 3),
    surv_shifted = round(res_s1.estimate; digits = 3),
)
```

## 12. Multiplicative and threshold shift policies

Beyond additive shifts, `CausalTargeted` provides multiplicative scaling
(`multiplicative_shift_policy`) and threshold policies (`threshold_shift_policy`,
"raise exposure to at least `c`") for realistic biological interventions
(Díaz & van der Laan, 2012; Díaz et al., 2023).

```@example policy-walk
using CausalTargeted

a = [0.4, 0.8, 1.2, 1.8, 2.5]
pol_mult = multiplicative_shift_policy()
pol_thr = threshold_shift_policy()

(
    original = a,
    scaled_down_20pct = round.(apply_policy_values(a, -0.2, pol_mult); digits = 2),
    threshold_bump_below_median = round.(apply_policy_values(a, 0.5, pol_thr); digits = 2),
)
```

## 13. Hierarchical Bayesian g-computation (clustered units)

When biological units are grouped in cages, pens, litters, or clinics and sample
sizes are small, `fit_bayesian_cluster_gcomp` fits a one-level random-intercept
Gaussian model via structured variational inference and evaluates marginal
policy contrasts with `bayesian_policy_contrast`. See also
[Bayesian Gaussian estimation](bayesian.md) and
[Bayesian logistic estimation](bayesian_logistic.md).

```@example bayes-cluster-walk
using CausalTargeted, DataFrames, LinearAlgebra, StableRNGs

rng = StableRNG(131)
n_clusters, per_cluster = 12, 8
n = n_clusters * per_cluster
cage = repeat(1:n_clusters, inner = per_cluster)
b_cage = 0.6 .* randn(rng, n_clusters)
W = randn(rng, n)
A = [rand(rng) < (1.0 / (1.0 + exp(-0.3 * W[i]))) ? "treated" : "control" for i in 1:n]
Y = 1.5 .+ 0.7 .* (A .== "treated") .+ 0.4 .* W .+ b_cage[cage] .+ 0.5 .* randn(rng, n)
df_cl = DataFrame(cage = cage, W = W, A = A, Y = Y)

# Design has intercept + treatment indicator + W (3 parameters)
prior = ClusterGaussianPrior(;
    mean = zeros(3),
    covariance = Matrix(4.0 * I, 3, 3),
    residual_shape = 2.0,
    residual_scale = 1.0,
    cluster_shape = 2.0,
    cluster_scale = 1.0,
)

fit = fit_bayesian_cluster_gcomp(df_cl, :Y, :A, [:W]; cluster = :cage, prior = prior)
pol_hi = discrete_static_policy("treated"; levels = ["control", "treated"])
pol_lo = discrete_static_policy("control"; levels = ["control", "treated"])

c_hi = bayesian_policy_contrast(fit, df_cl, pol_hi; deltas = [1.0], n_draws = 500, rng = StableRNG(132))
c_lo = bayesian_policy_contrast(fit, df_cl, pol_lo; deltas = [1.0], n_draws = 500, rng = StableRNG(132))
(
    status = fit.status,
    shift_vs_obs_treated = round(c_hi.mean[1]; digits = 3),
    shift_vs_obs_control = round(c_lo.mean[1]; digits = 3),
)
```

## Next steps

| Topic | Page |
|-------|------|
| Literature ↔ API map | [Methods and literature](methods.md) |
| Missingness strata and certificates | [Missingness](missingness.md) |
| Conservation / ecology defaults | [Small-*n* checklist](small_n.md) |
| Real and semi-synthetic cohorts | [Stress validation](stress_validation.md) |
| Symbol index | [API overview](api.md) |
| Narrative book | [CDCS](https://simonab.github.io/causal-dynamics-book/) |
