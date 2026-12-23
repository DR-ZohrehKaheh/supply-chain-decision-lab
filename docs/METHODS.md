# Model and simulation specification

## Decision timing

Choose continuous quantities q[s,p] in litres from supplier s for product p before outcomes are observed. Scenario w specifies demand d[w,p] and the usable delivery fraction a[w,s]. Every scenario uses the same initial purchase plan. Once initial arrivals and demand are observed, emergency purchasing e[w,p], unmet demand u[w,p] and leftover stock h[w,p] are determined.

The emergency decision assumes immediate availability up to a known independent cap per product. This is a two-stage, one-period model, rather than a sequential replenishment process. Demand is product-specific and no material substitution occurs.

## Feasibility

All quantities are nonnegative, with common first-stage constraints:

```text
sum_p q[s,p] <= supplier_capacity[s]                  for each supplier
sum_s,p purchase_cost[s,p] * q[s,p] <= initial_budget
```

For every scenario and product:

```text
initial_stock[p] + sum_s a[w,s]*q[s,p] + e[w,p] + u[w,p] - h[w,p] = d[w,p]
0 <= e[w,p] <= emergency_capacity[p]
```

Supplier capacity is total litres ordered across products. No separate warehouse-capacity constraint is imposed. Unmet demand is lost service within the period, not a backlog. Initial stock is already owned and has no additional procurement cost. Initial procurement is paid even when deliveries fail to arrive within the period. There is no salvage credit or accounting for later arrival of unavailable material.

## Loss and risk objective

```text
L[w] = sum_s,p purchase_cost[s,p]*q[s,p]
     + sum_p emergency_cost[p]*e[w,p]
     + sum_p shortage_cost[p]*u[w,p]
     + sum_p holding_cost[p]*h[w,p]

minimise mean_w L[w] + lambda * CVaR_alpha(L)
```

All scenarios have equal weight. For lambda > 0, auxiliary eta is unrestricted, z[w] is nonnegative, and:

```text
z[w] >= L[w] - eta
CVaR_alpha(L) = min_eta [eta + mean_w z[w] / (1-alpha)]
```

The first-stage purchase cost is inside each L[w] in the CVaR constraints. The CVaR term measures total cost, including deterministic procurement expenditure. Lambda is a dimensionless preference weight, not a probability. The objective uses mean + lambda × CVaR, not a convex mixture. The API permits alpha=0, for which empirical CVaR equals the mean; the demonstration uses alpha=.95.

The LP is solved with SciPy's HiGHS interface. Successful solver status is mandatory. Independently computed optimal recourse must reproduce the solver objective within stated numeric tolerances. No claim of global optimality over the unknown demand-generating distribution is made: the LP optimum is for the finite training scenario set.

## Independent recourse evaluator

Let b[p] = initial_stock[p] + sum_s a[s]*q[s,p] and deficit[p] = max(d[p]-b[p],0). Because shortage_cost > emergency_cost > 0 and holding_cost > 0, optimal recourse is:

```text
e[p] = min(deficit[p], emergency_capacity[p])
u[p] = deficit[p] - e[p]
h[p] = max(b[p]-d[p],0)
```

These componentwise formulas are valid because emergency caps are independent and there is no shared emergency budget. If those assumptions are extended, the evaluator must be replaced with a corresponding recourse optimisation. Validation rejects cost structures that would invalidate this evaluator.

## Synthetic scenario generation

Each product's demand is lognormal. For mean m and coefficient of variation v, sigma=sqrt(log(1+v²)) and d=m*exp(sigma*z-sigma²/2). A shared standard-normal factor and independent standard-normal factors generate z with the configured latent correlation. This latent correlation is not the Pearson correlation of the resulting demand levels.

Supplier-specific Bernoulli failures reduce availability to a specified fraction. An independent shared regional event further multiplies suppliers' delivery fractions. Demand is independent of both disruption mechanisms. This explicit choice is an assumption, not an estimated finding. Expected delivery factors in the Expected-value baseline are calculated analytically for these independent multiplicative events.

The default stress environment multiplies demand by 1.20, supplier-specific failure probabilities by 1.50 and the regional-event probability by 2, capping probabilities at 1. Partial-delivery fractions and recourse capacity remain fixed. Stress results are conditional on this specified shift.

## Evaluation design

The default master seed is 20261216. NumPy SeedSequence creates three child seeds, recorded in run_metadata.json: training, base evaluation and stress evaluation. Both stochastic policies use the same 300 training scenarios. Each evaluation environment contains 5,000 independent draws and is shared by all four policies. No policy selection or hyperparameter tuning uses evaluation outcomes. Sample sizes, risk weight, stress multipliers and seed were specified before the first full comparison.

Mean cost confidence intervals use a two-sided Student-t interval based on independent scenario costs. Cost differences are computed pairwise on matched scenarios before forming intervals, preserving the benefit of common random numbers. They describe Monte Carlo uncertainty conditional on fixed fitted policies and the selected synthetic model. They do not measure parameter-estimation error, training-sample variability or uncertainty in the model assumptions. CVaR is a point estimate; no CVaR confidence interval is claimed.

## Metric definitions

- **Mean cost:** average total simulated one-period cost, including initial procurement.
- **CVaR cost:** empirical upper-tail cost at alpha=.95; fractional probability mass at the boundary is included. This is not simply the mean of observations greater than or equal to an interpolated quantile.
- **Mean fill rate:** mean across replications of (total demand minus unmet demand)/total demand, with an all-zero-demand scenario defined as 1. Products are weighted by their litre demand within each scenario. This differs from pooling all weeks before taking a ratio.
- **Any-shortage probability:** fraction of scenarios with total unmet demand above 1e-6 litres. A small shortage can count here even if the fill rate is high.
- **Emergency/shortage litres:** scenario means across all three materials.
- **Paired difference:** cost of the named policy minus cost of Expected-value. A negative value favours the named policy.

All monetary inputs and results are illustrative EUR; the model is not a forecast of actual market prices.
