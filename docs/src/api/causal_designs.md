# Instruments, front-door, proximal & interference

```@meta
CurrentModule = CausalTargeted
```

The [study-design tutorial](../tutorial-designs.md) sets out the assumptions and interpretation of these estimators.

## Instrumental variables, front-door and proxy designs

```@docs
run_iv_estimator
run_frontdoor_estimator
run_proximal_gformula
```

## Partial interference

`run_partial_interference` accepts `handle_missing = :ipcw` for inverse-probability-of-observation
weighting and returns `propensity_diagnostics` (`min_propensity`, `max_propensity`,
`cluster_ess`, `max_weight_share`, `positivity_ok`).

```@docs
run_partial_interference
```
