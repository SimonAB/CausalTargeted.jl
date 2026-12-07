# Estimate a continuous exposure shift

```@meta
CurrentModule = CausalTargeted
```

How would mean health change if each animal's baseline log parasite burden
were lowered by half a unit? This synthetic example starts with the exposure
policy and causal graph, then estimates the contrast and checks what the
reported uncertainty supports. Run the Julia examples with CausalTargeted,
CausalDynamics, DAGMakie and StableRNGs in your environment.

## Define the exposure policies

Let ``A`` be baseline log parasite burden, ``W`` a centred baseline age score
and ``Y`` a later health score, where larger values mean better health. Use
``d_\delta(a) = a + \delta`` for each animal's natural exposure and
``d_0(a) = a`` as the reference. The estimand is an outcome-scale difference
in the target population.

```math
\tau(\delta) = \mathbb{E}[Y^{d_\delta}] - \mathbb{E}[Y^{d_0}].
```

For ``\delta=-0.5``, the contrast compares a half-unit reduction in log burden
with leaving burden at its natural value. Each modified exposure still depends
on the animal's natural exposure. [Haneuse & Rotnitzky (2013)](https://doi.org/10.1002/sim.5907)
formulate point-treatment policies of this kind.

## Connect the graph to the data

Age affects both burden and later health. In the synthetic graph it is their
only common cause. Use CausalDynamics to obtain the adjustment set, then pass its
column names to the estimator. The [CausalDynamics adjustment
tutorial](https://simonab.github.io/CausalDynamics.jl/dev/tutorial-adjustment/#Identify-an-adjustment-set)
works through how to read that result and what happens if a common cause is
unmeasured.

```@example exposure-policy
using CausalTargeted, CausalDynamics, DAGMakie, StableRNGs
nothing # hide
```

```@example exposure-policy
study = @dag begin
    W → A
    W → Y
    A → Y
    exposure = A
    outcome = Y
end
(; graph, id_to_idx) = derive_graph(study)
g = graph
names = Dict(index => Symbol(id.value) for (id, index) in id_to_idx)
query = TotalEffectQuery(:A, :Y)
identification = identify(g, query; node_names = names)
@assert identification.identifiable && identification.adjustment == [:W]

data, truth = simulate_linear_mtp(500; β_a = -0.5, rng = StableRNG(29))
identification.adjustment
```

Under the assumed graph, consistency and conditional support, we can identify
the policy mean by averaging the conditional outcome regression
``m(a,w)=\mathbb{E}[Y\mid A=a,W=w]`` at each shifted exposure and observed age.
The formula also applies to the reference by replacing the shift by the
identity. Here the simulated exposure given age has Gaussian support on the
whole real line. A large shift can still move observations into thin
conditional tails. See
[Díaz et al. (2023), §3](https://doi.org/10.1080/01621459.2021.1955691) and
[Petersen et al. (2012)](https://doi.org/10.1177/0962280210386207).

## From outcome prediction to a causal contrast

The outcome regression predicts health given burden and age. Averaging those
predictions at shifted burdens gives a plug-in estimate of the policy mean.
Exposure modelling supplies density ratios that describe how the policy changes
the exposure distribution. The estimator uses these ratios with outcome residuals
to correct the initial estimate. Both fitted components are called *nuisance*
models because the target is the policy contrast, rather than their coefficients.

Cross-fitting estimates these components on training folds and evaluates them
on held-out animals. This separates each animal’s contribution from the models
trained for it; it does not remove confounding omitted from the causal model.
The targeted update then adjusts the initial outcome predictions using the
policy-specific weighted residual information. [Díaz et al. (2023)](https://doi.org/10.1080/01621459.2021.1955691)

## Estimate the policy contrast

Pass the modified and reference exposures as two vectors in the original data
row order. Here the direct [`lmtp_tmle_contrast`](@ref) uses a single Gaussian
regression learner for each nuisance fit, fits on training folds and predicts on
held-out rows. It then targets the two policy means separately. Under the
supported uncapped Gaussian route it reports Wald limits from the influence
curve of their paired difference. For the single-time-point influence function
see [Díaz et al. (2023), Theorem 2](https://doi.org/10.1080/01621459.2021.1955691).
For the weighting and targeting implementation see the
[uncertainty contract](methods.md#Targeting-and-uncertainty-contract).

```@example exposure-policy
function fit_shift(data, adjustment, δ; cap_weights = false)
    lmtp_tmle_contrast(
        data, :A, :Y, adjustment, data.A .+ δ, data.A, 3, StableRNG(30);
        density_ratio = :gaussian,
        learners_outcome = (:glm,),
        learners_trt = (:glm,),
        weight_truncation = cap_weights,
    )
end

δ = -0.5
fit = fit_shift(data, identification.adjustment, δ)
@assert fit.inference_status == :available
@assert fit.lower < fit.estimate < fit.upper
@assert abs(fit.estimate - truth.shift_effect(δ)) < 0.1
(estimate = fit.estimate, lower = fit.lower, upper = fit.upper,
    simulated_truth = truth.shift_effect(δ))
```

The estimate is about 0.27 health-score units. The simulated outcome coefficient
for burden is ``-0.5``, so the true contrast for a shift of ``-0.5`` is
``(-0.5)\times(-0.5)=0.25``. The observed difference between the estimate and
the truth is for this one dataset.

## Explore and interpret the results

Choose a shift and toggle weight truncation. The shift changes the estimand.
Truncation changes the estimation and uncertainty calculations for that shift.
Each fit uses the same simulated data and fold seed.

```@setup exposure-policy
shifts = (-0.25, -0.5, -1.0)
rows = map(Iterators.product(shifts, (false, true))) do (shift, cap)
    result = fit_shift(data, identification.adjustment, shift; cap_weights = cap)
    expected_status = cap ? :truncated_weights : :available
    @assert result.inference_status == expected_status
    @assert all(isfinite, (result.lower, result.upper)) == !cap
    interval = cap ? "Unavailable with capped weights" :
        "$(round(result.lower; digits = 3)) to $(round(result.upper; digits = 3))"
    estimate = round(result.estimate; digits = 3)
    target = truth.shift_effect(shift)
    hidden = shift == δ && !cap ? "" : " hidden"
    """<tr data-shift="$shift" data-capped="$cap"$hidden>
      <td>$estimate</td><td>$target</td><td>$interval</td>
    </tr>"""
end

explorer = """
<section id="exposure-policy-explorer" aria-label="Continuous exposure shift explorer">
  <fieldset disabled>
    <legend><strong>Exposure shift and weight settings</strong></legend>
    <label>Change in log burden
      <select>
        <option value="-0.25">−0.25</option>
        <option value="-0.5" selected>−0.5</option>
        <option value="-1.0">−1.0</option>
      </select>
    </label>
    &ensp;<label><input type="checkbox"> Cap density-ratio weights</label>
  </fieldset>
  <noscript><p>The table shows the uncapped half-unit reduction.</p></noscript>
  <p role="status"></p>
  <table>
    <thead><tr><th scope="col">Estimated contrast</th><th scope="col">Simulated truth</th>
      <th scope="col">Ordinary 95% Wald interval</th></tr></thead>
    <tbody>$(join(rows))</tbody>
  </table>
</section>
<script>
(() => {
  const explorer = document.getElementById("exposure-policy-explorer");
  const shift = explorer.querySelector("select");
  const cap = explorer.querySelector('input[type="checkbox"]');
  const status = explorer.querySelector('[role="status"]');
  explorer.querySelector("fieldset").disabled = false;
  function update() {
    const capped = String(cap.checked);
    explorer.querySelectorAll("tbody tr").forEach(row => {
      row.hidden = row.dataset.shift !== shift.value || row.dataset.capped !== capped;
      if (!row.hidden) {
        const values = row.cells;
        status.textContent = "Estimate " + values[0].textContent + ". Interval: " + values[2].textContent + ".";
      }
    });
  }
  explorer.addEventListener("change", update);
  update();
})();
</script>
"""
```

```@example exposure-policy
Base.HTML(explorer) # hide
```

A capped fit can return a finite point estimate while withholding its ordinary
influence-curve interval. A reported interval for an uncapped fit still depends
on overlap, nuisance estimation and the regularity conditions for this
estimand. For bounded exposures and weak overlap, compare the alternatives in
[Continuous shift and tilting policies](continuous_policies.md), then check the
[diagnostic interfaces](api/diagnostics_missingness.md). For exact inputs and
outputs, see the [continuous LMTP API](api/lmtp.md).

If locations may share unmeasured causes of exposure and outcome, see the
[mapped Spatial+ example](spatial_confounding.md#Map-spatial-confounding-on-a-real-sampling-network)
for a separate continuous-exposure analysis.

If the next question is how an effect acts through a measured intermediate,
define a mediation estimand using the
[CausalMediation tutorial](https://simonab.github.io/CausalMediation.jl/dev/tutorial-mediation/).
The shift contrast here reports the total effect of changing burden on health.

## Inspect the same model with the data

The graph and complete numeric synthetic data can also be inspected together
in CausalWorkbench. This optional live session uses the authored `study` from
above; no second graph is needed.

```julia
using CausalWorkbench, Bonito
server = dag_studio(study, data)
# After inspecting the model and data:
close(server)
```

Compare the declared roles, graphical implications and available estimation
settings with the analysis above. Tests of graphical implications can challenge
assumptions under their statistical conditions; passing them does not establish
that the graph is causally correct. The live estimation settings must still
match the chosen policy contrast. See the [workbench guide](https://simonab.github.io/CausalWorkbench.jl/dev/guide/).
