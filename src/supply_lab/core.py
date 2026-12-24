"""Two-stage procurement LP and independent fixed-plan simulation.

All inputs describe a fictional company. No network access or external data.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix


@dataclass
class Case:
    products: list[str]
    suppliers: list[str]
    cost: np.ndarray
    capacity: np.ndarray
    budget: float
    initial_stock: np.ndarray
    demand_mean: np.ndarray
    demand_cv: np.ndarray
    demand_correlation: float
    failure_probability: np.ndarray
    disrupted_fraction: np.ndarray
    regional_event_probability: float
    regional_fraction: np.ndarray
    emergency_capacity: np.ndarray
    emergency_cost: np.ndarray
    shortage_cost: np.ndarray
    holding_cost: np.ndarray
    case_name: str = "Fictional sourcing case"
    unit: str = "litres"
    currency: str = "illustrative EUR"

    def __post_init__(self):
        s, p = len(self.suppliers), len(self.products)
        if not s or not p or len(set(self.suppliers)) != s or len(set(self.products)) != p:
            raise ValueError("Products and suppliers must be nonempty and uniquely named")
        for field in ("cost", "capacity", "initial_stock", "demand_mean", "demand_cv",
                      "failure_probability", "disrupted_fraction", "regional_fraction",
                      "emergency_capacity", "emergency_cost", "shortage_cost", "holding_cost"):
            value = np.asarray(getattr(self, field), dtype=float).copy()
            expected = (s, p) if field == "cost" else ((s,) if field in
                ("capacity", "failure_probability", "disrupted_fraction", "regional_fraction") else (p,))
            if value.shape != expected or not np.isfinite(value).all() or (value < 0).any():
                raise ValueError(f"Invalid shape, nonfinite or negative values: {field}")
            setattr(self, field, value)
        if not np.isfinite(self.budget) or self.budget < 0:
            raise ValueError("Budget must be finite and nonnegative")
        for field in ("failure_probability", "disrupted_fraction", "regional_fraction"):
            if (getattr(self, field) > 1).any():
                raise ValueError(f"{field} must be in [0, 1]")
        for field in ("demand_correlation", "regional_event_probability"):
            if not np.isfinite(getattr(self, field)) or not 0 <= getattr(self, field) <= 1:
                raise ValueError(f"{field} must be in [0, 1]")
        if (self.demand_mean <= 0).any() or (self.cost <= 0).any() or (self.holding_cost <= 0).any():
            raise ValueError("Demand means, purchase and holding costs must be positive")
        if (self.emergency_cost <= 0).any() or (self.shortage_cost <= self.emergency_cost).any():
            raise ValueError("Require shortage_cost > emergency_cost > 0")


@dataclass
class Scenarios:
    demand: np.ndarray  # [scenario, product]
    availability: np.ndarray  # [scenario, supplier]

    def __post_init__(self):
        self.demand = np.asarray(self.demand, dtype=float)
        self.availability = np.asarray(self.availability, dtype=float)
        if self.demand.ndim != 2 or self.availability.ndim != 2:
            raise ValueError("Scenario arrays must be two dimensional")
        if self.demand.shape[0] == 0 or self.demand.shape[0] != self.availability.shape[0]:
            raise ValueError("Scenario arrays require equal nonzero row counts")
        if not np.isfinite(self.demand).all() or not np.isfinite(self.availability).all():
            raise ValueError("Scenarios must be finite")
        if (self.demand < 0).any() or (self.availability < 0).any() or (self.availability > 1).any():
            raise ValueError("Demand must be nonnegative and availability in [0,1]")

    def validate_for(self, case: Case):
        if self.demand.shape[1] != len(case.products) or self.availability.shape[1] != len(case.suppliers):
            raise ValueError("Scenario dimensions do not match case")


@dataclass
class Plan:
    quantities: np.ndarray
    objective: float
    status: str


def load_case(path: str | Path) -> Case:
    return Case(**json.loads(Path(path).read_text(encoding="utf-8")))


def generate_scenarios(case: Case, n: int, seed: int, stress: bool = False) -> Scenarios:
    """Independent one-week worlds, not a time series.

    Lognormal marginal demand has configured mean/CV. The configured correlation
    is for latent normal factors, not the resulting demand levels. Regional and
    supplier events are independent of demand and compound multiplicatively.
    """
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1:
        raise ValueError("n must be a positive integer")
    rng = np.random.default_rng(seed)
    p, s = len(case.products), len(case.suppliers)
    rho = case.demand_correlation
    z = np.sqrt(rho) * rng.standard_normal((n, 1)) + np.sqrt(1 - rho) * rng.standard_normal((n, p))
    sigma = np.sqrt(np.log1p(case.demand_cv ** 2))
    demand = case.demand_mean * np.exp(sigma * z - sigma ** 2 / 2)
    probabilities = np.minimum(1, case.failure_probability * (1.5 if stress else 1))
    failures = rng.random((n, s)) < probabilities
    availability = np.where(failures, case.disrupted_fraction, 1.0)
    region_p = min(1, case.regional_event_probability * (2 if stress else 1))
    regional = rng.random(n) < region_p
    availability *= np.where(regional[:, None], case.regional_fraction, 1.0)
    if stress:
        demand *= 1.20
    return Scenarios(demand, availability)


def expected_scenario(case: Case) -> Scenarios:
    """Expected-value approximation E[a], E[d], not perfect information."""
    a = (1 - case.failure_probability * (1 - case.disrupted_fraction))
    a *= 1 - case.regional_event_probability * (1 - case.regional_fraction)
    return Scenarios(case.demand_mean[None, :], a[None, :])


def empirical_cvar(loss: np.ndarray, alpha: float = 0.95) -> float:
    """Exact empirical upper-tail CVaR, including fractional boundary mass."""
    x = np.asarray(loss, dtype=float)
    if x.ndim != 1 or len(x) == 0 or not np.isfinite(x).all() or not 0 <= alpha < 1:
        raise ValueError("Require finite nonempty losses and 0 <= alpha < 1")
    eta = np.quantile(x, alpha, method="inverted_cdf")
    return float(eta + np.maximum(x - eta, 0).mean() / (1 - alpha))


def evaluate_plan(case: Case, scenarios: Scenarios, quantities: np.ndarray) -> dict:
    """Analytic optimal recourse under independent per-product emergency caps."""
    scenarios.validate_for(case)
    q = np.asarray(quantities, dtype=float)
    if q.shape != case.cost.shape or not np.isfinite(q).all() or (q < -1e-7).any():
        raise ValueError("Invalid procurement quantities")
    if (q.sum(axis=1) > case.capacity + 1e-6).any() or (q * case.cost).sum() > case.budget + 1e-5:
        raise ValueError("Procurement violates capacity or budget")
    q = np.maximum(q, 0)
    available = case.initial_stock + scenarios.availability @ q
    deficit = np.maximum(scenarios.demand - available, 0)
    emergency = np.minimum(deficit, case.emergency_capacity)
    unmet = deficit - emergency
    leftover = np.maximum(available - scenarios.demand, 0)
    procurement_cost = float((q * case.cost).sum())
    cost = procurement_cost + emergency @ case.emergency_cost + unmet @ case.shortage_cost + leftover @ case.holding_cost
    fill = np.divide(scenarios.demand.sum(axis=1) - unmet.sum(axis=1), scenarios.demand.sum(axis=1),
                     out=np.ones(len(cost)), where=scenarios.demand.sum(axis=1) > 0)
    return dict(cost=cost, procurement_cost=procurement_cost, available=available,
                emergency=emergency, unmet=unmet, leftover=leftover, fill_rate=fill)


def optimise(case: Case, scenarios: Scenarios, risk_weight: float = 0, alpha: float = 0.95) -> Plan:
    """Minimise E[L] + risk_weight * CVaR_alpha(L), L includes procurement."""
    scenarios.validate_for(case)
    if not np.isfinite(risk_weight) or risk_weight < 0 or not 0 <= alpha < 1:
        raise ValueError("Require finite nonnegative risk_weight and 0 <= alpha < 1")
    n, p = scenarios.demand.shape
    s = len(case.suppliers)
    nq, nr = s * p, n * p
    e0, u0, h0 = nq, nq + nr, nq + 2 * nr
    eta_idx, z0 = nq + 3 * nr, nq + 3 * nr + 1
    use_cvar = risk_weight > 0
    nv = nq + 3 * nr + (1 + n if use_cvar else 0)
    obj = np.zeros(nv)
    obj[:nq] = case.cost.ravel()
    for offset, costs in ((e0, case.emergency_cost), (u0, case.shortage_cost), (h0, case.holding_cost)):
        obj[offset:offset + nr] = np.tile(costs, n) / n
    if use_cvar:
        obj[eta_idx], obj[z0:] = risk_weight, risk_weight / (n * (1 - alpha))
    eq = lil_matrix((nr, nv))
    for w in range(n):
        for j in range(p):
            r = w * p + j
            eq[r, np.arange(s) * p + j] = scenarios.availability[w]
            eq[r, e0 + r], eq[r, u0 + r], eq[r, h0 + r] = 1, 1, -1
    ub = lil_matrix((s + 1 + (n if use_cvar else 0), nv))
    for i in range(s):
        ub[i, i * p:(i + 1) * p] = 1
    ub[s, :nq] = case.cost.ravel()
    if use_cvar:
        for w in range(n):
            r = s + 1 + w
            ub[r, :nq] = case.cost.ravel()
            for offset, costs in ((e0, case.emergency_cost), (u0, case.shortage_cost), (h0, case.holding_cost)):
                ub[r, offset + w * p:offset + (w + 1) * p] = costs
            ub[r, eta_idx], ub[r, z0 + w] = -1, -1
    bounds = [(0, None)] * nv
    for w in range(n):
        for j in range(p):
            bounds[e0 + w * p + j] = (0, case.emergency_capacity[j])
    if use_cvar:
        bounds[eta_idx] = (None, None)
    rhs = np.r_[case.capacity, case.budget, np.zeros(n) if use_cvar else []]
    result = linprog(obj, A_ub=ub.tocsr(), b_ub=rhs, A_eq=eq.tocsr(),
                     b_eq=(scenarios.demand - case.initial_stock).ravel(), bounds=bounds,
                     method="highs", options={"time_limit": 120})
    if not result.success:
        raise RuntimeError(f"Optimisation failed: {result.message}")
    q = np.maximum(result.x[:nq].reshape(s, p), 0)
    losses = evaluate_plan(case, scenarios, q)["cost"]
    recomputed = float(losses.mean() + risk_weight * empirical_cvar(losses, alpha))
    if not np.isclose(recomputed, result.fun, rtol=1e-7, atol=1e-5):
        raise RuntimeError("Objective and independent recourse calculation disagree")
    return Plan(q, float(result.fun), result.message)


def mean_ci(values: np.ndarray) -> tuple[float, float]:
    """Approximate 95% Student-t interval for an IID scenario mean."""
    from scipy.stats import t
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Mean interval requires at least two finite observations")
    half = float(t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    return float(x.mean() - half), float(x.mean() + half)
