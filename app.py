"""Local interactive decision comparison; run with streamlit run app.py."""
from dataclasses import replace
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from supply_lab import __version__
from supply_lab.core import Case
from supply_lab.experiment import run_experiment

st.set_page_config(page_title="Supply Chain Decision Lab", page_icon="📦", layout="wide")
st.title("Supply Chain Decision Lab")
st.markdown("**Procurement optimisation and simulation under supply disruption.**")
try:
    config_text = (Path(__file__).parent / "config" / "case.json").read_text(encoding="utf-8")
    configured_case = Case(**json.loads(config_text))
except (OSError, ValueError, TypeError) as error:
    st.error(f"The case configuration could not be loaded: {error}")
    st.stop()
st.caption(f"{configured_case.case_name}. All demand, prices and supply risks are synthetic. Version {__version__}.")

@st.cache_data(show_spinner=False)
def compute(config_text: str, budget: float, risk: float, seed: int):
    # File content participates in the cache key, so edits cannot reuse old results.
    case = replace(Case(**json.loads(config_text)), budget=float(budget))
    return run_experiment(case, train_n=300, test_n=5000, seed=seed, risk_weight=risk)

with st.sidebar:
    st.header("Decision settings")
    with st.form("settings"):
        default_budget = float(configured_case.budget)
        budget = st.slider(
            "Initial purchasing budget (EUR)", min(8000.0, default_budget),
            max(24000.0, default_budget), default_budget,
            step=1000.0 if default_budget % 1000 == 0 else 0.01,
        )
        risk = st.slider("CVaR weight", 0.0, 2.0, 0.5, 0.1)
        seed = st.number_input("Random seed", min_value=0, max_value=2147483647, value=20261216, step=1)
        submitted = st.form_submit_button("Compare policies")
    st.caption("Budget applies to initial orders. Emergency purchases and shortage penalties are additional costs.")

if submitted or "experiment" not in st.session_state or st.session_state.get("config_text") != config_text:
    with st.spinner("Solving sourcing plans and simulating independent scenarios…"):
        try:
            st.session_state.experiment = compute(config_text, budget, risk, int(seed))
        except (ValueError, RuntimeError) as error:
            st.error(f"The scenario comparison could not be completed: {error}")
            st.stop()
        st.session_state.config_text = config_text
result = st.session_state.experiment
st.caption(f"Displayed run: budget EUR {result['case'].budget:,.0f}; CVaR weight {result['settings']['risk_weight']}; seed {result['settings']['seed']}. Use Compare policies to apply changed settings.")
environment = st.radio("Evaluation environment", ["Base", "Stress"], horizontal=True)
if environment == "Stress":
    st.info("Stress: demand +20%, supplier failure probabilities ×1.5, regional-event probability ×2 (probabilities capped at 1). The original plans remain fixed.")
frame = result["summary"].query("environment == @environment").set_index("policy")
st.subheader("Cost and service trade-offs")
st.dataframe(frame[["mean_cost", "mean_cost_ci_low", "mean_cost_ci_high", "cvar_cost", "mean_fill_rate", "any_shortage_probability"]].rename(columns={
    "mean_cost":"Mean cost (EUR)", "mean_cost_ci_low":"Mean cost: 95% CI lower", "mean_cost_ci_high":"Mean cost: 95% CI upper",
    "cvar_cost":"CVaR 95% cost (EUR)", "mean_fill_rate":"Mean fill rate (0–1)", "any_shortage_probability":"Probability of any shortage (0–1)"}))
st.bar_chart(
    frame[["mean_cost", "cvar_cost"]].rename(columns={"mean_cost":"Mean cost", "cvar_cost":"CVaR 95%"}),
    stack=False, y_label="Weekly cost (EUR)",
)
st.caption("300 planning scenarios; 5,000 independent simulation replications per environment. Every policy faces the same evaluation draws. Confidence intervals describe simulation error for fixed plans under these assumptions.")
st.subheader("Recommended order quantities by policy")
selected = st.selectbox("Inspect a plan", list(result["plans"]))
st.dataframe(pd.DataFrame(result["plans"][selected].quantities, index=result["case"].suppliers, columns=result["case"].products).round(2))
st.caption("Quantities are litres. Initial orders cannot adapt to simulated future outcomes.")
with st.expander("Scope and model assumptions"):
    st.markdown("A single weekly purchasing decision with continuous quantities. Demand and delivery outcomes become known before capped emergency purchasing. Unsatisfied demand incurs a penalty; leftover material incurs holding cost. Orders are paid in full even when unavailable within the week. The simulation compares independent weeks, with no inventory carry-over. Parameters are illustrative and require company-specific validation before operational use.")
    st.markdown("[CVaR method](https://sites.math.washington.edu/~rtr/papers/rtr187-CVaR2.pdf) · [SciPy optimisation](https://docs.scipy.org/doc/scipy/reference/optimize.linprog-highs.html)")
