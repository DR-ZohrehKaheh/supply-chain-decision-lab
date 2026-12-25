# Reproducible synthetic experiment

Each policy is evaluated on the same 5,000 base scenarios and the same 5,000 stress scenarios. The stochastic optimisation uses a separate sample of 300 planning scenarios.

All amounts and companies are fictional. These are simulation outcomes, not observed commercial savings.

## What does resilience cost?

[Compare the four policies interactively](https://dr-zohrehkaheh.github.io/procurement.html) by varying the share of stress weeks. The calculator combines the means in this [results table](summary.csv) with fixed purchasing plans.

The risk-aware plan (stochastic mean-CVaR) fills **93.36%** of demand on average under stress, compared with **91.51%** for stochastic expected cost. This is a gain of **1.85 percentage points**.

![Weekly mean cost for two policies in simulated baseline and stress settings](procurement-comparison.svg)

| Comparison with stochastic expected cost | Baseline | Stress |
| --- | ---: | ---: |
| Change in mean weekly cost | +1.94% | −4.30% |
| Approximate change in illustrative EUR | +401 | −1,290 |

**How often would stress need to occur?** If the two plans stay fixed and the only criterion is mean cost, weighting these two environments gives equal mean costs at a stress share of about 23.7%. With 30% weight on stress, for example, the risk-aware plan costs about €106 less per simulated week. These are illustrative weights. The simulation does not estimate the chance of disruption.

The calculation uses the unrounded means in [summary.csv](summary.csv). Multiply each policy’s baseline mean by the baseline share and its stress mean by the stress share, then add. The model also lets a buyer weigh tail costs and shortages.

[Model assumptions](../docs/METHODS.md) · [Numerical verification](../docs/VALIDATION.md)

## All four policies

| Environment | Policy | Mean cost | CVaR cost | Mean fill rate |
|---|---|---:|---:|---:|
| Base | Nominal deterministic | 25,856.94 | 72,745.57 | 89.04% |
| Base | Expected-value | 23,531.70 | 59,284.21 | 92.72% |
| Base | Stochastic expected cost | 20,616.72 | 42,221.94 | 97.84% |
| Base | Stochastic mean-CVaR | 21,017.59 | 39,905.74 | 98.49% |
| Stress | Nominal deterministic | 43,206.83 | 101,186.82 | 76.45% |
| Stress | Expected-value | 36,799.75 | 87,981.55 | 83.05% |
| Stress | Stochastic expected cost | 30,001.99 | 68,288.66 | 91.51% |
| Stress | Stochastic mean-CVaR | 28,712.27 | 65,607.97 | 93.36% |

![Mean costs and 95% confidence intervals](cost_comparison.png)

![Cost distributions](cost_distribution.png)

## Interpretation

Compare policies on the same evaluation scenarios. Negative paired cost differences favour the named policy over Expected-value. Intervals quantify Monte Carlo error conditional on the fitted plan and assumed generator; they do not capture model uncertainty or training-sample variability.

CVaR uses alpha=0.95; it is an empirical tail-cost estimate, with no confidence interval reported. The risk objective is mean cost + lambda × CVaR of total cost, with lambda=0.5.

Stress evaluation increases demand by 20%, supplier failure probabilities by 50% (capped at 1), and regional-event probability twofold (capped at 1). Plans are not retrained on stress outcomes.

Procurement budget constrains initial purchasing only; emergency and shortage costs are additional. See ../docs/METHODS.md for assumptions and mathematical specification.
