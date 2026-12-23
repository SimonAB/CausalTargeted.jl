# References

```@meta
CurrentModule = CausalTargeted
```

Bibliographic keys match the CDCS book file `references.bib` where possible, so chapters and
package docs stay aligned. Prefer DOIs when citing externally.

## Modified treatment policies and LMTP

- Haneuse, S., & Rotnitzky, A. (2013). Estimation of the effect of interventions that modify the received treatment. *Statistics in Medicine*, *32*(30), 5260–5277. [doi:10.1002/sim.5907](https://doi.org/10.1002/sim.5907) — key `Haneuse2013`

- Díaz Muñoz, I., & van der Laan, M. J. (2012). Population intervention causal effects based on stochastic interventions. *Biometrics*, *68*(2), 541–549. [doi:10.1111/j.1541-0420.2011.01685.x](https://doi.org/10.1111/j.1541-0420.2011.01685.x) — key `diaz2012stochastic`

- Schindl, K., Shen, S., & Kennedy, E. H. (2024). Incremental effects for continuous exposures (bounded exponential-tilting stochastic interventions). — conceptual basis for `ExponentialTiltPolicy` / `estimate_exponential_tilt` alongside Díaz & Hejazi (2020) (`diaz2020mediation`)

- Díaz, I., Williams, N., Hoffman, K. L., & Schenck, E. J. (2023). Nonparametric causal effects based on longitudinal modified treatment policies. *Journal of the American Statistical Association*, *118*(542), 846–857. [doi:10.1080/01621459.2021.1955691](https://doi.org/10.1080/01621459.2021.1955691) — key `diaz2023lmtp`

- Williams, N. T., & Díaz, I. (2023). lmtp: An R package for estimating the causal effects of modified treatment policies. *Observational Studies*. [muse.jhu.edu/article/883479](https://muse.jhu.edu/article/883479) — key `williams2023lmtp`

- Díaz, I., Hoffman, K. L., & Hejazi, N. S. (2024). Causal survival analysis under competing risks using longitudinal modified treatment policies. *Lifetime Data Analysis*, *30*, 213–236. [doi:10.1007/s10985-023-09606-7](https://doi.org/10.1007/s10985-023-09606-7) — key `diaz2024survival` (`SurvivalPolicy`, `CompetingRiskSurvivalPolicy`, `run_survival_lmtp`)

- Rosenblum, M., & van der Laan, M. J. (2010). Targeted Maximum Likelihood Estimation of the Parameter of a Marginal Structural Model. *The International Journal of Biostatistics*, *6*(2). [doi:10.2202/1557-4679.1238](https://doi.org/10.2202/1557-4679.1238) — key `rosenblum2010msm` (`run_repeated_outcome_msm` / `run_parametric_repeated_msm`)

## Targeted learning and Super Learner

- van der Laan, M. J., & Rubin, D. (2006). Targeted maximum likelihood learning. *The International Journal of Biostatistics*, *2*(1). — key `vanderlaan2006targeted`

- van der Laan, M. J., Polley, E. C., & Hubbard, A. E. (2007). Super learner. *Statistical Applications in Genetics and Molecular Biology*, *6*(1). — key `vanderlaan2007super`

- Phillips, R. V., van der Laan, M. J., Lee, H., & Gruber, S. (2023). Practical considerations for specifying a super learner. *International Journal of Epidemiology*, *52*(4), 1276–1285. [doi:10.1093/ije/dyad023](https://doi.org/10.1093/ije/dyad023) — key `phillips2023super` (ensemble SL vs discrete SL / `:cv_selector`)

- van der Laan, M. J., & Rose, S. (2011). *Targeted Learning: Causal Inference for Observational and Experimental Data*. Springer. — key `vanderlaan2011targeted`

- van der Laan, M. J., & Rose, S. (2018). *Targeted Learning in Data Science*. Springer. — key `vanderlaan2018targeted`

- Schuler, M. S., & Rose, S. (2017). Targeted maximum likelihood estimation for causal inference in observational studies. *American Journal of Epidemiology*, *185*(1), 65–73. — key `schuler2017targeted`

- Zheng, W., & van der Laan, M. J. (2011). Cross-validated targeted minimum-loss-based estimation. In van der Laan & Rose (2011). — key `zheng2011crossfitting`

- Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2018). Double/debiased machine learning for treatment and structural parameters. *The Econometrics Journal*, *21*(1), C1–C68. [doi:10.1111/ectj.12097](https://doi.org/10.1111/ectj.12097) — key `chernozhukov2018double`

## Mediation (natural, interventional, stochastic)

- Robins, J. M., & Greenland, S. (1992). Identifiability and exchangeability for direct and indirect effects. *Epidemiology*, *3*(2), 143–155. — key `robins1992estimation`

- Pearl, J. (2001). Direct and indirect effects. In *UAI*. — key `pearl2001direct`

- VanderWeele, T. J. (2015). *Explanation in Causal Inference: Methods for Mediation and Interaction*. Oxford University Press. — key `vanderweele2015explanation`

- Vansteelandt, S., & Daniel, R. M. (2017). Interventional effects for mediation analysis with multiple mediators. *Epidemiology*, *28*(2), 258–265. [doi:10.1097/EDE.0000000000000596](https://doi.org/10.1097/EDE.0000000000000596) — key `vansteelandt2017interventional`

- Díaz, I., & Hejazi, N. S. (2020). Causal mediation analysis for stochastic interventions. *Journal of the Royal Statistical Society: Series B*, *82*(3), 661–683. [doi:10.1111/rssb.12362](https://doi.org/10.1111/rssb.12362) — key `diaz2020mediation`

- Hejazi, N. S., Rudolph, K. E., van der Laan, M. J., & Díaz, I. (2023). Nonparametric causal mediation analysis for stochastic interventional (in)direct effects. *Biostatistics*, *24*(3), 686–707. [doi:10.1093/biostatistics/kxac002](https://doi.org/10.1093/biostatistics/kxac002) — key `hejazi2023stochastic`

- Liu, R., Williams, N. T., Rudolph, K. E., & Díaz, I. (2024). General targeted machine learning for modern causal mediation analysis. arXiv:2408.14620. [doi:10.48550/arXiv.2408.14620](https://doi.org/10.48550/arXiv.2408.14620) — key `liu2024mediation`

- Liu, R., Williams, N. T., Rudolph, K. E., & Díaz, I. (2025). crumble: A comprehensive framework for modern causal mediation analysis with intermediate confounding. arXiv:2604.09902. [doi:10.48550/arXiv.2604.09902](https://doi.org/10.48550/arXiv.2604.09902) — key `liu2025crumble`

## Positivity, g-methods, and textbooks

- Robins, J. (1986). A new approach to causal inference in mortality studies with a sustained exposure period. *Mathematical Modelling*, *7*, 1393–1512. — key `robins1986new`

- Robins, J. M., Hernán, M. A., & Brumback, B. (2000). Marginal structural models and causal inference in epidemiology. *Epidemiology*, *11*(5), 550–560. — key `robins2000marginal`

- Petersen, M. L., Porter, K. E., Gruber, S., Wang, Y., & van der Laan, M. J. (2012). Diagnosing and responding to violations in the positivity assumption. *Statistical Methods in Medical Research*, *21*(1), 31–54. [doi:10.1177/0962280210386207](https://doi.org/10.1177/0962280210386207) — key `petersen2012positivity`

- Hernán, M. A., & Robins, J. M. (2020). *Causal Inference: What If*. Chapman & Hall/CRC. — key `hernan2020causal`

## Sensitivity analysis

- Cinelli, C., & Hazlett, C. (2020). Making sense of sensitivity: Extending omitted variable bias. *Journal of the Royal Statistical Society: Series B*, *82*(1), 39–67. [doi:10.1111/rssb.12348](https://doi.org/10.1111/rssb.12348) — key `cinelli2020sensitivity`

- VanderWeele, T. J., & Ding, P. (2017). Sensitivity analysis in observational research: introducing the E-value. *Annals of Internal Medicine*, *167*(4), 268–274. — key `vanderweele2017sensitivity`

- Rosenbaum, P. R. (2002). *Observational Studies* (2nd ed.). Springer. — key `rosenbaum2002observational`

- Dorn, J., & Guo, K. (2023). Sharp sensitivity analysis for inverse propensity weighting via quantile balancing. *Journal of the American Statistical Association*, *118*(544), 2645–2657. [doi:10.1080/01621459.2022.2069572](https://doi.org/10.1080/01621459.2022.2069572)

- Imbens, G. W., & Manski, C. F. (2004). Confidence intervals for partially identified parameters. *Econometrica*, *72*(6), 1845–1857. [doi:10.1111/j.1468-0262.2004.00555.x](https://doi.org/10.1111/j.1468-0262.2004.00555.x)

- Manski, C. F. (2003). *Partial Identification of Probability Distributions*. Springer. [doi:10.1007/b97478](https://doi.org/10.1007/b97478) — key `manski2003partial`

- Imai, K., Keele, L., & Yamamoto, T. (2010). Identification, inference, and sensitivity analysis for causal mediation effects. *Statistical Science*, *25*(1), 51–71. — key `imai2010identification`

## Cohort comparisons, transport and alternative study designs

- Sant’Anna, P. H. C., & Zhao, J. (2020). Doubly robust difference-in-differences estimators. *Journal of Econometrics*, *219*(1), 101–122. [doi:10.1016/j.jeconom.2020.06.003](https://doi.org/10.1016/j.jeconom.2020.06.003)

- Callaway, B., & Sant’Anna, P. H. C. (2021). Difference-in-differences with multiple time periods. *Journal of Econometrics*, *225*(2), 200–230. [doi:10.1016/j.jeconom.2020.12.001](https://doi.org/10.1016/j.jeconom.2020.12.001)
- Conley, T. G., & Taber, C. R. (2011). Inference with "difference in differences" with a small number of policy changes. *The Review of Economics and Statistics*, *93*(1), 113–125. [doi:10.1162/REST_a_00049](https://doi.org/10.1162/REST_a_00049)

- Dahabreh, I. J., Robertson, S. E., Steingrimsson, J. A., Stuart, E. A., & Hernán, M. A. (2020). Extending inferences from a randomized trial to a new target population. *Statistics in Medicine*, *39*(14), 1999–2014. [doi:10.1002/sim.8426](https://doi.org/10.1002/sim.8426) — key `dahabreh2019extending`

- Hudgens, M. G., & Halloran, M. E. (2008). Toward causal inference with interference. *Journal of the American Statistical Association*, *103*(482), 832–842. [doi:10.1198/016214508000000292](https://doi.org/10.1198/016214508000000292)

- Liu, L., Hudgens, M. G., & Becker-Dreps, S. (2016). On inverse probability-weighted estimators in the presence of interference. *Biometrika*, *103*(4), 829–842. [doi:10.1093/biomet/asw047](https://doi.org/10.1093/biomet/asw047)

- Angrist, J. D., Imbens, G. W., & Rubin, D. B. (1996). Identification of causal effects using instrumental variables. *Journal of the American Statistical Association*, *91*(434), 444–455. [doi:10.1080/01621459.1996.10476902](https://doi.org/10.1080/01621459.1996.10476902) — key `angrist1994identification`

- Anderson, T. W., & Rubin, H. (1949). Estimation of the parameters of a single equation in a complete system of stochastic equations. *The Annals of Mathematical Statistics*, *20*(1), 46–63. [doi:10.1214/aoms/1177730090](https://doi.org/10.1214/aoms/1177730090) — key `anderson1949estimation`

- Andrews, D. W. K., Cheng, X., & Guggenberger, P. (2020). Generic results for establishing the asymptotic size of confidence sets and tests. *Journal of Econometrics*, *218*(2), 496–531. [doi:10.1016/j.jeconom.2020.04.027](https://doi.org/10.1016/j.jeconom.2020.04.027) — key `andrews2020generic`

- Davidson, R., & MacKinnon, J. G. (2014). Confidence sets based on inverting Anderson–Rubin tests. *The Econometrics Journal*, *17*(2), S39–S58. [doi:10.1111/ectj.12015](https://doi.org/10.1111/ectj.12015) — key `davidson2014confidence`

- Andrews, I., Stock, J. H., & Sun, L. (2019). Weak instruments in IV regression. *Annual Review of Economics*, *11*, 727–753. [doi:10.1146/annurev-economics-080218-025643](https://doi.org/10.1146/annurev-economics-080218-025643) — key `andrews2019weak`

- Pearl, J. (1995). Causal diagrams for empirical research. *Biometrika*, *82*(4), 669–688. [doi:10.1093/biomet/82.4.669](https://doi.org/10.1093/biomet/82.4.669)

- Gupta, S., Lipton, Z. C., & Childers, D. (2021). [Estimating treatment effects with observed confounders and mediators](https://proceedings.mlr.press/v161/gupta21b.html). *PMLR*, 161, 982–991. Book key `gupta2021estimating`.

- Fulcher, I. R., Shpitser, I., Marealle, S., & Tchetgen Tchetgen, E. J. (2020). Robust inference on population indirect causal effects: the generalized front door criterion. *Journal of the Royal Statistical Society: Series B*, *82*(1), 199–214. [Full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC7845925/)

- Tchetgen Tchetgen, E. J., Ying, A., Cui, Y., Shi, X., & Miao, W. (2024). An introduction to proximal causal inference. *Statistical Science*, *39*(3), 375–390. [doi:10.1214/23-STS911](https://doi.org/10.1214/23-STS911)

## Structural identification (upstream: CausalDynamics)

- Pearl, J. (2009). *Causality: Models, Reasoning, and Inference* (2nd ed.). Cambridge University Press. — key `pearl2009causality`

- Shpitser, I., & Pearl, J. (2006). Identification of joint interventional distributions in recursive semi-Markovian causal models. In *AAAI*. — key `shpitser2006identification`

- Spirtes, P., Glymour, C., & Scheines, R. (2000). *Causation, Prediction, and Search* (2nd ed.). MIT Press. — key `spirtes2000causation`

## Benchmark and stress-cohort data

Used by the application stress harness (see [Stress validation](stress_validation.md)); not
bundled inside this package.

- Liu, W., McNeilly, T. N., Mitchell, M., Burgess, S. T. G., Nisbet, A. J., Matthews, J. B., & Babayan, S. A. (2022). Vaccine-induced time- and age-dependent mucosal immunity to gastrointestinal parasite infection. *npj Vaccines*, *7*, 78. [doi:10.1038/s41541-022-00501-0](https://doi.org/10.1038/s41541-022-00501-0) — CircVax sheep phenotype ([SimonAB/Liu2022](https://github.com/SimonAB/Liu2022))
- Hill, J. L. (2011). Bayesian nonparametric modeling for causal inference. *Journal of Computational and Graphical Statistics*, *20*(1), 217–240 — IHDP NPCI construction; CEVAE mirror [AMLab-Amsterdam/CEVAE](https://github.com/AMLab-Amsterdam/CEVAE)
- Louizos, C., Shalit, U., Mooij, J., Sontag, D., Zemel, R., & Welling, M. (2017). Causal effect inference with deep latent-variable models. *NeurIPS* — IHDP / Twins mirrors
- LaLonde, R. J. (1986). Evaluating the econometric evaluations of training programs with experimental data. *American Economic Review*, *76*(4), 604–620 — NSW experiment; `MatchIt::lalonde` (via [Rdatasets](https://vincentarelbundock.github.io/Rdatasets/)) pairs its treated men with survey comparison units
- Dehejia, R. H., & Wahba, S. (1999). Causal effects in nonexperimental studies… *JASA* — experimental sample with two years of prior earnings (`causaldata::nsw_mixtape`) and CPS observational counterpart (`causaldata::cps_mixtape`)
- Imai, K., Keele, L., & Tingley, D. (2010). A general approach to causal mediation analysis. *Psychological Methods* — JOBS II (`mediation::jobs`)

## Spatial tutorial data

- Menne, M. J., Durre, I., Vose, R. S., Gleason, B. E., & Houston, T. G. (2012). An overview of the Global Historical Climatology Network-Daily database. *Journal of Atmospheric and Oceanic Technology*, *29*(7), 897–910. [doi:10.1175/JTECH-D-11-00103.1](https://doi.org/10.1175/JTECH-D-11-00103.1) — key `Menne2012`. The [NOAA station inventory](https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-daily) provides the sample locations.
- U.S. Census Bureau (2024). Cartographic Boundary File, State and Equivalent Entities, 1:20,000,000. [Download and file description](https://www.census.gov/geographies/mapping-files/2024/geo/carto-boundary-file.html).

## Related software

- R packages [`lmtp`](https://cran.r-project.org/package=lmtp) and [`crumble`](https://cran.r-project.org/package=crumble) — methodological companions cited above
- [CausalDynamics.jl](https://github.com/SimonAB/CausalDynamics.jl) — identification layer for this package
- [CausalMediation.jl](https://github.com/SimonAB/CausalMediation.jl) — mediation EIF / façades
- [DAGMakie.jl](https://github.com/SimonAB/DAGMakie.jl) — DAG figures
- [TMLE.jl](https://github.com/TARGENE/TMLE.jl) — point-treatment CM / ATE / AIE
- [CDCS book](https://simonab.github.io/causal-dynamics-book/) — narrative companion; stress harness under `scripts/stress_harness/`

## Selection bias

- Hernán, M. A., Hernández-Díaz, S., & Robins, J. M. (2004). A structural approach to selection bias. *Epidemiology*, *15*(5), 615–625. [doi:10.1097/01.ede.0000135174.63482.43](https://doi.org/10.1097/01.ede.0000135174.63482.43) — key `Hernan2004`

## Longitudinal prediction-powered inference

- Angelopoulos, A. N., Bates, S., Fannjiang, C., Jordan, M. I. & Zrnic, T. (2023). [Prediction-powered inference](https://doi.org/10.1126/science.adi6000). *Science*, 382, 669–674. Key `angelopoulos2023ppi`.
- Robins, J. M., Rotnitzky, A. & Zhao, L. P. (1995). [Analysis of semiparametric regression models for repeated outcomes in the presence of missing data](https://doi.org/10.1080/01621459.1995.10476493). *Journal of the American Statistical Association*, 90, 106–121. Key `robins1995repeated`.
- Li, K., Chen, X. & Wu, Z. (2026). [Longitudinal prediction-powered inference](https://arxiv.org/abs/2612.15781v1). Preprint, version 1. Key `li2026longitudinalppi`.
