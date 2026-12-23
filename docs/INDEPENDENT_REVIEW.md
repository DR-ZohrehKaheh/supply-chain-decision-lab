# Mathematical and numerical checks

This note summarises computational checks on the prototype dated 16 December 2026. The checks are part of the project documentation. They carry no external peer review or certification. The [original review](https://github.com/DR-ZohrehKaheh/supply-chain-decision-lab/blob/301f7325ca139190f451871a4f501ebe4fa91766/docs/INDEPENDENT_REVIEW.md) records how the assessment was prepared.

## Scope inspected

- `src/supply_lab/core.py`
- `src/supply_lab/experiment.py`
- `app.py` (source review)
- `config/case.json`
- [Model assumptions and equations](METHODS.md)
- Saved procurement plans, summary metrics, paired comparisons and run metadata

The scenario generator, expected-value approximation, two-stage linear program,
analytic recourse calculation, empirical CVaR calculation and evaluation workflow
were inspected. Browser rendering is outside this review's scope; interface
execution checks are recorded separately in the project's validation record.

## Findings

The model commits to one procurement matrix before demand and deliveries are known. Emergency purchases, unmet demand and leftover inventory vary by scenario. Supplier
capacities and the procurement budget are applied to that shared procurement
matrix.

The CVaR inequalities include procurement expenditure as well as recourse costs.
Consequently, the solved objective is the documented
`mean(total_cost) + risk_weight * CVaR(total_cost)`. Omitting procurement from the
tail-risk term would change the sourcing decision. An independent post-solve
recourse calculation checks the returned objective.

The analytic recourse rule is valid because emergency purchasing is cheaper than
the shortage penalty, emergency caps are independent by product, and there is no
shared emergency budget. Emergency purchases fill only an existing deficit;
remaining deficits are unmet demand. Positive holding costs prevent gratuitous
excess recourse inventory in the LP.

The empirical CVaR implementation uses the variational definition and correctly
retains fractional probability mass at the tail boundary. It does not substitute
the mean of observations above an interpolated quantile.

Training, base evaluation and stress evaluation use separate recorded random
streams. All policies are chosen before evaluation and face identical draws
within an evaluation environment. Stress outcomes are not used to refit a policy.
The paired comparisons subtract the Expected-value policy's cost from each
alternative's cost on the same scenario before calculating intervals. This is
consistent with their documented direction and use of common random numbers.

In this configured run, stochastic expected-cost purchasing reduces mean cost relative to the
Expected-value baseline, while the mean-CVaR plan spends more on initial orders
and has lower tail cost and higher mean fill rate. These are configuration-specific
comparisons, not universal dominance claims. The Methods document distinguishes
simulation sampling error from parameter or training uncertainty and specifies
the exact meaning of fill rate. The dashboard identifies the settings of the
displayed run, so unsubmitted form edits do not silently relabel old results.

## Numerical checks and expected values

| Check | Expected result | Observed result |
|---|---|---|
| Deterministic demand of 10, purchase cost 2, sufficient capacity and budget | Order 10; total cost 20 | Matched |
| Complete delivery failure, demand 10, emergency cap 3, emergency cost 5, shortage cost 20 | Order 0; total cost 155 | Matched |
| Two equally likely demands 0 and 10; purchase cost 4, holding cost 1, shortage cost 6, no emergency capacity; risk weight 0 | Order 0; expected cost 30 | Matched |
| Same two-scenario case; CVaR level 0.5 and risk weight 2 | Order 60/7; objective 900/7 | Matched |
| Losses `[1, 2, 3, 4]`, CVaR level 0.625 | CVaR 11/3 | Matched |
| Losses `[1, 1, 1, 4]`, CVaR level 0.5 | CVaR 2.5 | Matched |
| Losses `[1, 2, 3, 4]`, CVaR level 0 | CVaR equals mean 2.5 | Matched |
| 50 random one-product, one-supplier risk-neutral instances | LP objective agrees with exhaustive enumeration of all cost-function breakpoints | Matched to relative tolerance 1e-8 and absolute tolerance 1e-6 |
| 100,000 synthetic scenarios from the default case | Empirical demand and availability means agree with configured expectations | Each within 1% relative error |
| Three-product stochastic plan with CVaR | Material balances, supplier capacities, procurement budget and independently recomputed objective agree | Passed |
| Eight saved policy/environment combinations | Recompute cost, fill rate, exact tail CVaR and Student-t mean intervals from saved orders, config and evaluation seeds, without using the project's recourse or metric helpers | Matched to relative tolerance 1e-10 |
| Six saved paired policy comparisons | Recompute matched-scenario cost differences and Student-t intervals | Matched to relative tolerance 1e-10 |

The randomized breakpoint check varied initial inventory, emergency capacity,
supplier capacity, procurement budget, costs and zero/partial/full delivery. It
used an independently constructed one-dimensional objective rather than the
project's recourse function as its oracle.

These are bounded checks of the prototype. They do not prove correctness for all
possible inputs or establish performance for a real company.

## Interpreting the results

- Each scenario is an independent single-week world. The simulation does not
  carry inventory, backlogs or in-transit orders between weeks.
- Purchased quantities are paid in full even when unavailable before the
  planning deadline. No later delivery credit or salvage value is modelled.
- The budget constrains regular procurement only. Emergency costs and shortage
  penalties are accounted for in the objective, outside that budget.
- Shortage costs are illustrative penalties, not verified accounting losses.
- Emergency sourcing is dependable up to the configured per-product caps.
- The configured demand correlation refers to latent normal factors; lognormal
  demand levels do not generally have that same Pearson correlation.
- The reported per-scenario fill rate aggregates litres across products. Its
  average is a mean of scenario ratios, not a pooled demand-weighted fill rate or
  a guarantee for every product.
- Out-of-sample results describe the chosen synthetic distribution. A confidence
  interval for a simulation mean measures Monte Carlo error conditional on that
  distribution and fixed plan, not uncertainty about real-world parameters.
- The default training sample has 300 scenarios and a 95% CVaR level, so the
  empirical optimization tail has probability mass equivalent to 15 scenarios.
  The separately simulated 5,000-scenario evaluation estimates conditional
  performance; it does not establish stability across alternative training sets.

## Methodological reference

R. T. Rockafellar and S. Uryasev, *Conditional Value-at-Risk for General Loss
Distributions*, author manuscript dated 28 November 2001:
<https://sites.math.washington.edu/~rtr/papers/rtr187-CVaR2.pdf>.
The manuscript explicitly covers finite-scenario loss distributions and the
variational CVaR formulation used here. The procurement case and its synthetic
parameters are project-specific; the optimization and risk-measure principles
are established methods.
