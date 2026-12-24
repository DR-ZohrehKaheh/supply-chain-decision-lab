"""Independent numerical oracles and model invariants for the sourcing model."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from supply_lab.core import (
    Case, Scenarios, empirical_cvar, evaluate_plan, expected_scenario,
    generate_scenarios, load_case, mean_ci, optimise,
)


@pytest.fixture
def toy():
    return Case(
        products=["Material"], suppliers=["Supplier"], cost=[[2]],
        capacity=[100], budget=200, initial_stock=[0], demand_mean=[10],
        demand_cv=[0], demand_correlation=0, failure_probability=[0],
        disrupted_fraction=[0], regional_event_probability=0,
        regional_fraction=[1], emergency_capacity=[2], emergency_cost=[5],
        shortage_cost=[9], holding_cost=[1],
    )


@pytest.fixture
def case():
    return load_case(Path(__file__).resolve().parents[1] / "config" / "case.json")


def test_deterministic_purchase_with_existing_inventory(toy):
    case = replace(toy, initial_stock=[4])
    plan = optimise(case, Scenarios([[10]], [[1]]))
    # Six units at 2 EUR dominate emergency procurement at 5 EUR.
    assert plan.quantities.item() == pytest.approx(6)
    assert plan.objective == pytest.approx(12)


def test_binding_budget_and_emergency_capacity(toy):
    case = replace(toy, budget=10)
    plan = optimise(case, Scenarios([[10]], [[1]]))
    # Buy five, expedite two, leave three unmet: 10 + 10 + 27 = 47.
    assert plan.quantities.item() == pytest.approx(5)
    assert plan.objective == pytest.approx(47)


def test_surplus_stock_does_not_trigger_purchases(toy):
    case = replace(toy, initial_stock=[12])
    plan = optimise(case, Scenarios([[10]], [[1]]))
    assert plan.quantities.item() == pytest.approx(0)
    assert plan.objective == pytest.approx(2)


def test_nonanticipative_plan_cannot_choose_per_scenario(toy):
    case = replace(toy, cost=[[4]], shortage_cost=[6], emergency_capacity=[0])
    worlds = Scenarios([[0], [10]], [[1], [1]])
    plan = optimise(case, worlds)
    # For 0<=q<=10, E[L]=30+1.5q, so q=0. Perfect hindsight
    # would buy only in the high-demand world and cost 20 on average.
    assert plan.quantities.shape == (1, 1)
    assert plan.quantities.item() == pytest.approx(0)
    assert plan.objective == pytest.approx(30)
    assert plan.objective > 20


def test_cvar_optimisation_matches_analytic_intersection(toy):
    case = replace(toy, cost=[[4]], shortage_cost=[6], emergency_capacity=[0])
    worlds = Scenarios([[0], [10]], [[1], [1]])
    plan = optimise(case, worlds, risk_weight=2, alpha=0.5)
    # Total scenario costs are 5q and 60-2q. At alpha=.5 CVaR is
    # their maximum. E[L]+2*max(L) is minimised at q=60/7.
    assert plan.quantities.item() == pytest.approx(60 / 7)
    assert plan.objective == pytest.approx(900 / 7)


@pytest.mark.parametrize("loss,alpha,answer", [
    ([1, 2, 3, 4], 0.625, 11 / 3),  # fractional boundary mass
    ([1, 1, 4, 4], 0.5, 4),
    ([1, 1, 4, 4], 0.25, 3),
    ([2, 2, 2], 0.99, 2),
    ([1, 2, 3, 4], 0, 2.5),
    ([-5, -2, 1], 0.5, 0),
])
def test_empirical_cvar_exact_known_tails(loss, alpha, answer):
    assert empirical_cvar(np.array(loss), alpha) == pytest.approx(answer)


def test_recourse_arithmetic_mass_balance_and_paid_failed_orders(toy):
    worlds = Scenarios([[10], [10], [0]], [[0.5], [1], [1]])
    q = np.array([[8.0]])
    before = q.copy()
    result = evaluate_plan(toy, worlds, q)
    # World 1: four delivered, two emergency, four unmet. Pay all 8 ordered.
    np.testing.assert_allclose(result["cost"], [16 + 10 + 36, 16 + 10, 16 + 8])
    np.testing.assert_allclose(result["emergency"].ravel(), [2, 2, 0])
    np.testing.assert_allclose(result["unmet"].ravel(), [4, 0, 0])
    np.testing.assert_allclose(result["fill_rate"], [0.6, 1, 1])
    np.testing.assert_allclose(
        result["available"] + result["emergency"] + result["unmet"] - result["leftover"],
        worlds.demand,
    )
    np.testing.assert_array_equal(q, before)


def test_optimised_training_cost_dominates_feasible_baselines(case):
    train = generate_scenarios(case, 35, seed=111)
    optimum = optimise(case, train)
    deterministic = optimise(case, expected_scenario(case))
    for q in (deterministic.quantities, np.zeros_like(case.cost)):
        baseline_mean = evaluate_plan(case, train, q)["cost"].mean()
        assert optimum.objective <= baseline_mean + 1e-5
    assert np.all(optimum.quantities.sum(axis=1) <= case.capacity + 1e-6)
    assert np.sum(optimum.quantities * case.cost) <= case.budget + 1e-5


def test_seed_reproducibility_and_separate_evaluation_draws(case):
    train = generate_scenarios(case, 40, seed=100)
    repeat = generate_scenarios(case, 40, seed=100)
    heldout = generate_scenarios(case, 40, seed=101)
    np.testing.assert_array_equal(train.demand, repeat.demand)
    np.testing.assert_array_equal(train.availability, repeat.availability)
    assert not np.array_equal(train.demand, heldout.demand)
    assert not np.array_equal(train.availability, heldout.availability)


def test_synthetic_marginal_means_and_mean_delivery_factor(case):
    worlds = generate_scenarios(case, 40000, seed=3209)
    np.testing.assert_allclose(worlds.demand.mean(axis=0), case.demand_mean, rtol=0.01)
    np.testing.assert_allclose(worlds.availability.mean(axis=0), expected_scenario(case).availability[0], atol=0.006)


def test_regional_event_is_shared_across_suppliers(case):
    case = replace(case, failure_probability=[0, 0, 0], regional_event_probability=1)
    worlds = generate_scenarios(case, 5, seed=62)
    np.testing.assert_array_equal(worlds.availability, np.tile(case.regional_fraction, (5, 1)))


def test_same_seed_stress_has_higher_demand_and_no_better_availability(case):
    base = generate_scenarios(case, 100, seed=12)
    stress = generate_scenarios(case, 100, seed=12, stress=True)
    np.testing.assert_allclose(stress.demand, 1.2 * base.demand)
    assert np.all(stress.availability <= base.availability)


@pytest.mark.parametrize("kwargs", [
    {"budget": -1}, {"budget": np.nan}, {"cost": [[-1]]},
    {"capacity": [np.inf]}, {"failure_probability": [1.01]},
    {"demand_correlation": -0.1}, {"regional_fraction": [1.01]},
    {"emergency_cost": [9]}, {"holding_cost": [0]},
])
def test_invalid_case_is_rejected(toy, kwargs):
    with pytest.raises(ValueError):
        replace(toy, **kwargs)


@pytest.mark.parametrize("demand,availability", [
    ([[1]], [[-0.1]]), ([[1]], [[1.1]]), ([[np.nan]], [[1]]),
    ([[-1]], [[1]]), ([1], [[1]]), ([[1], [2]], [[1]]), ([], []),
])
def test_invalid_scenarios_are_rejected(demand, availability):
    with pytest.raises(ValueError):
        Scenarios(demand, availability)


def test_scenario_product_dimension_must_match_case(toy):
    with pytest.raises(ValueError, match="dimensions"):
        optimise(toy, Scenarios([[1, 2]], [[1]]))


@pytest.mark.parametrize("risk_weight,alpha", [(-1, 0.95), (np.inf, 0.95), (1, 1), (1, -0.1), (1, np.nan)])
def test_invalid_risk_settings_are_rejected(toy, risk_weight, alpha):
    with pytest.raises(ValueError):
        optimise(toy, Scenarios([[10]], [[1]]), risk_weight, alpha)


@pytest.mark.parametrize("quantities", [[[-1]], [[np.nan]], [[101]], [[201]], [[1, 2]]])
def test_invalid_or_infeasible_plans_are_rejected(toy, quantities):
    with pytest.raises(ValueError):
        evaluate_plan(toy, Scenarios([[10]], [[1]]), quantities)


def test_budget_violation_is_rejected_even_below_capacity(toy):
    with pytest.raises(ValueError, match="budget"):
        evaluate_plan(replace(toy, budget=10), Scenarios([[10]], [[1]]), [[6]])


@pytest.mark.parametrize("n", [0, -1, 1.5, True])
def test_invalid_scenario_count_is_rejected(toy, n):
    with pytest.raises(ValueError):
        generate_scenarios(toy, n, seed=1)


def test_mean_interval_known_constant_sample():
    assert mean_ci(np.full(20, 7.0)) == pytest.approx((7.0, 7.0))
    with pytest.raises(ValueError):
        mean_ci(np.array([1.0]))
