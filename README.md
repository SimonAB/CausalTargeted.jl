# CausalTargeted.jl

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21703329.svg)](https://doi.org/10.5281/zenodo.21703329)
[![Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://simonab.github.io/CausalTargeted.jl/dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Part of the [Causal Dynamics of Complex Systems (CDCS)](https://simonab.github.io/cdcs/) Julia package ecosystem. An early draft of [*Causal Dynamics of Complex Systems*](https://simonab.github.io/causal-dynamics-book/) uses the packages as a pedagogical implementation.

CausalTargeted estimates effects of continuous, discrete, and longitudinal exposures once an adjustment set is known. It covers longitudinal modified treatment policies, repeated-outcome profiles, positivity and sensitivity diagnostics, and parametric or Bayesian g-computation. The estimators are Julia-native implementations of published methods. Identification is delegated to [CausalDynamics.jl](https://github.com/SimonAB/CausalDynamics.jl). Method details, worked examples, and the API live in the [documentation](https://simonab.github.io/CausalTargeted.jl/dev/).

**Design principles:** [DESIGN.md](DESIGN.md) · [NAMING.md](NAMING.md) · [BOUNDARIES.md](BOUNDARIES.md) · [ecosystem](https://github.com/SimonAB/causal-dynamics-book/blob/main/packages/DESIGN_PRINCIPLES.md)

> On the Julia **General** registry (`Pkg.add("CausalTargeted")`). Requires Julia **1.13+**.
> Hard dependency: [CausalDynamics.jl](https://github.com/SimonAB/CausalDynamics.jl).

## Installation

```julia
using Pkg
Pkg.add("CausalTargeted")
```

Development tip of `main`:

```julia
Pkg.add([
    PackageSpec(url="https://github.com/SimonAB/CausalDynamics.jl.git"),
    PackageSpec(url="https://github.com/SimonAB/CausalTargeted.jl.git"),
])
```

From a local clone:

```julia
Pkg.develop([
    PackageSpec(path="path/to/CausalDynamics.jl"),
    PackageSpec(path="path/to/CausalTargeted.jl"),
])
```

API changes are listed in [CHANGELOG.md](CHANGELOG.md).

## Quick start

```julia
using CausalTargeted, CausalDynamics

df, _ = simulate_linear_mtp(200)
opts = recommend_run_options(size(df, 1); engine = :lmtp)
grid = run_lmtp_grid(
    df, :A, :Y;
    baseline = [:W],
    deltas = [-0.5, 0.0, 0.5],
    folds = opts.folds,
    learners_outcome = opts.learners_outcome,
    learners_trt = opts.learners_trt,
    parallel = opts.parallel,
    positivity = opts.positivity,
)
```

Further walk-throughs are in [Getting started](https://simonab.github.io/CausalTargeted.jl/dev/getting-started/).

## Documentation

- [Documenter site](https://simonab.github.io/CausalTargeted.jl/dev/)
- [Getting started](https://simonab.github.io/CausalTargeted.jl/dev/getting-started/)
- [Methods](https://simonab.github.io/CausalTargeted.jl/dev/methods/)
- [Case studies](https://simonab.github.io/CausalTargeted.jl/dev/showcases/)
- [References](https://simonab.github.io/CausalTargeted.jl/dev/references/)
- [CDCS book](https://simonab.github.io/causal-dynamics-book/)

## Acknowledgements

Developed in the [CDCS Julia package set](https://github.com/SimonAB/causal-dynamics-book/tree/main/packages). Maintainer: [Simon A. Babayan](https://orcid.org/0000-0002-4949-1117).

The estimators follow the identification and efficient-influence theory of Díaz, Williams, Hoffman, Schenck, Hejazi, Rudolph, Liu, and collaborators, and the targeted-learning and Super Learner programme of van der Laan, Polley, Hubbard, Rose, and co-authors. Closest R companions are [`lmtp`](https://cran.r-project.org/package=lmtp), [`SuperLearner`](https://cran.r-project.org/package=SuperLearner), and [`tmle`](https://cran.r-project.org/package=tmle). Point-treatment CM, ATE, and AIE remain in [TMLE.jl](https://github.com/TARGENE/TMLE.jl). Interventional mediation lives in [CausalMediation.jl](https://github.com/SimonAB/CausalMediation.jl).

## Related literature

Selected papers implemented here are listed below. The full list is in [References](https://simonab.github.io/CausalTargeted.jl/dev/references/).

- Díaz Muñoz & van der Laan (2012). Population intervention causal effects based on stochastic interventions. *Biometrics*. [doi:10.1111/j.1541-0420.2011.01685.x](https://doi.org/10.1111/j.1541-0420.2011.01685.x)
- Díaz, Williams, Hoffman & Schenck (2023). Nonparametric causal effects based on longitudinal modified treatment policies. *JASA*. [doi:10.1080/01621459.2021.1955691](https://doi.org/10.1080/01621459.2021.1955691)
- Díaz, Hoffman & Hejazi (2024). Causal survival analysis under competing risks using LMTPs. *Lifetime Data Analysis*. [doi:10.1007/s10985-023-09606-7](https://doi.org/10.1007/s10985-023-09606-7)
- Rosenblum & van der Laan (2010). TMLE of MSM parameters. *IJB*. [doi:10.2202/1557-4679.1238](https://doi.org/10.2202/1557-4679.1238)
- van der Laan, Polley & Hubbard (2007); van der Laan & Rose (2011). Super Learner and targeted learning
- Cinelli & Hazlett (2020). Making sense of sensitivity. *JRSS-B*. [doi:10.1111/rssb.12348](https://doi.org/10.1111/rssb.12348)

## License

MIT License — see [LICENSE](LICENSE).

## Citation

See [CITATION.cff](CITATION.cff) or:

```bibtex
@software{causaltargeted2026,
  author = {Babayan, Simon A.},
  title  = {CausalTargeted.jl: Cross-fitted LMTP and targeted estimation},
  year   = {2026},
  doi    = {10.5281/zenodo.21703329},
  url    = {https://github.com/SimonAB/CausalTargeted.jl}
}
```
