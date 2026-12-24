"""Workflow and UI checks beyond the model's analytical unit tests."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest

from supply_lab.core import empirical_cvar, load_case
from supply_lab.experiment import run_experiment, save_results

ROOT = Path(__file__).resolve().parents[1]


def test_exported_replications_reconstruct_metrics_and_paired_differences(tmp_path):
    result = run_experiment(load_case(ROOT / "config/case.json"), train_n=30, test_n=120)
    save_results(result, tmp_path)
    data = pd.read_csv(tmp_path / "replications.csv")
    summary = pd.read_csv(tmp_path / "summary.csv")
    pairs = pd.read_csv(tmp_path / "paired_comparisons.csv")
    for row in summary.itertuples():
        rows = data[(data.environment == row.environment) & (data.policy == row.policy)]
        assert len(rows) == 120
        assert row.mean_cost == pytest.approx(rows.cost.mean())
        assert row.cvar_cost == pytest.approx(empirical_cvar(rows.cost.to_numpy()))
        assert row.mean_fill_rate == pytest.approx(rows.fill_rate.mean())
        assert row.mean_cost_ci_low <= row.mean_cost <= row.mean_cost_ci_high
    for row in pairs.itertuples():
        pivot = data[data.environment == row.environment].pivot(index="replication", columns="policy", values="cost")
        assert row.mean_cost_difference == pytest.approx((pivot[row.policy] - pivot["Expected-value"]).mean())
    meta = json.loads((tmp_path / "run_metadata.json").read_text())
    assert len(set(meta["child_seeds"])) == 3
    assert all("Optimal" in status for status in meta["solver_status"].values())
    assert (tmp_path / "cost_comparison.png").stat().st_size > 1000


def test_fixed_seed_reproduces_end_to_end_policy_comparison():
    case = load_case(ROOT / "config/case.json")
    first = run_experiment(case, train_n=20, test_n=80, seed=900)
    second = run_experiment(case, train_n=20, test_n=80, seed=900)
    pd.testing.assert_frame_equal(first["summary"], second["summary"])
    for name in first["plans"]:
        np.testing.assert_array_equal(first["plans"][name].quantities, second["plans"][name].quantities)


def test_dashboard_applies_budget_and_risk_and_displays_all_policies():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 4
    app.slider[0].set_value(8000)
    app.slider[1].set_value(1.0)
    app.button[0].click().run()
    app.radio[0].set_value("Stress").run()
    assert not app.exception
    result = app.session_state.experiment
    assert result["case"].budget == 8000
    assert result["settings"]["risk_weight"] == 1.0
    assert len(app.dataframe[0].value) == 4
    for plan in result["plans"].values():
        assert (plan.quantities * result["case"].cost).sum() <= 8000 + 1e-5
    app.selectbox[0].set_value("Stochastic mean-CVaR").run()
    assert not app.exception
    assert app.dataframe[1].value.shape == (3, 3)
