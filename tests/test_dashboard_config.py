"""Configuration changes must invalidate both cached and displayed results."""
import json
from pathlib import Path
import shutil

import numpy as np
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]


def test_dashboard_uses_configured_budget_on_load_and_reload(tmp_path):
    shutil.copyfile(ROOT / "app.py", tmp_path / "app.py")
    (tmp_path / "config").mkdir()
    path = tmp_path / "config" / "case.json"
    case = json.loads((ROOT / "config" / "case.json").read_text(encoding="utf-8"))
    app = AppTest.from_file(str(tmp_path / "app.py"), default_timeout=45)
    for budget in (12500, 6000):
        case["budget"] = budget
        path.write_text(json.dumps(case), encoding="utf-8")
        app.run()
        assert not app.exception
        assert app.slider[0].value == budget
        assert app.session_state.experiment["case"].budget == budget
        assert (app.session_state.experiment["summary"].procurement_cost <= budget + 1e-5).all()


def test_dashboard_reloads_changed_case_without_changing_controls(tmp_path):
    shutil.copyfile(ROOT / "app.py", tmp_path / "app.py")
    (tmp_path / "config").mkdir()
    path = tmp_path / "config" / "case.json"
    shutil.copyfile(ROOT / "config" / "case.json", path)
    app = AppTest.from_file(str(tmp_path / "app.py"), default_timeout=45).run()
    assert not app.exception
    previous_case = app.session_state.experiment["case"]
    previous_costs = app.session_state.experiment["summary"].mean_cost.to_numpy().copy()
    changed = json.loads(path.read_text(encoding="utf-8"))
    changed["demand_mean"] = (previous_case.demand_mean * 1.4).tolist()
    path.write_text(json.dumps(changed), encoding="utf-8")

    # A normal rerun must not continue displaying results from obsolete inputs.
    app.run()
    assert not app.exception
    np.testing.assert_array_equal(app.session_state.experiment["case"].demand_mean,
                                  changed["demand_mean"])
    assert not np.array_equal(previous_costs,
                              app.session_state.experiment["summary"].mean_cost.to_numpy())

    # Submitting unchanged controls must also retain the refreshed configuration.
    app.button[0].click().run()
    assert not app.exception
    np.testing.assert_array_equal(app.session_state.experiment["case"].demand_mean,
                                  changed["demand_mean"])


def test_invalid_case_shows_error_instead_of_stale_results(tmp_path):
    shutil.copyfile(ROOT / "app.py", tmp_path / "app.py")
    (tmp_path / "config").mkdir()
    path = tmp_path / "config" / "case.json"
    original = (ROOT / "config" / "case.json").read_text(encoding="utf-8")
    path.write_text(original, encoding="utf-8")
    app = AppTest.from_file(str(tmp_path / "app.py"), default_timeout=45).run()
    assert not app.exception
    assert len(app.dataframe) == 2
    path.write_text('{"incomplete":', encoding="utf-8")
    app.run()
    assert not app.exception
    assert len(app.error) == 1
    assert len(app.dataframe) == 0
    path.write_text(original, encoding="utf-8")
    app.run()
    assert not app.exception
    assert len(app.error) == 0
    assert len(app.dataframe) == 2
