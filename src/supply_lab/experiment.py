"""Reproducible, paired out-of-sample comparisons; no test-set tuning."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from .core import (Case, Scenarios, empirical_cvar, evaluate_plan, expected_scenario,
                   generate_scenarios, load_case, mean_ci, optimise)


def run_experiment(case: Case, train_n: int = 300, test_n: int = 5000,
                   seed: int = 20261216, risk_weight: float = 0.5,
                   alpha: float = 0.95) -> dict:
    if test_n < 2:
        raise ValueError("test_n must be at least 2 for confidence intervals")
    children = np.random.SeedSequence(seed).spawn(3)
    seeds = [int(c.generate_state(1)[0]) for c in children]
    train = generate_scenarios(case, train_n, seeds[0])
    worlds = {"Base": generate_scenarios(case, test_n, seeds[1]),
              "Stress": generate_scenarios(case, test_n, seeds[2], stress=True)}
    nominal = Scenarios(case.demand_mean[None, :], np.ones((1, len(case.suppliers))))
    plans = {
        "Nominal deterministic": optimise(case, nominal),
        "Expected-value": optimise(case, expected_scenario(case)),
        "Stochastic expected cost": optimise(case, train),
        "Stochastic mean-CVaR": optimise(case, train, risk_weight, alpha),
    }
    rows, comparisons, detailed = [], [], {}
    for environment, scenarios in worlds.items():
        detail = {name: evaluate_plan(case, scenarios, plan.quantities) for name, plan in plans.items()}
        detailed[environment] = detail
        for name, data in detail.items():
            low, high = mean_ci(data["cost"])
            rows.append(dict(environment=environment, policy=name,
                mean_cost=float(data["cost"].mean()), mean_cost_ci_low=low, mean_cost_ci_high=high,
                cvar_cost=empirical_cvar(data["cost"], alpha),
                mean_fill_rate=float(data["fill_rate"].mean()),
                any_shortage_probability=float((data["unmet"].sum(axis=1) > 1e-6).mean()),
                mean_shortage_litres=float(data["unmet"].sum(axis=1).mean()),
                mean_emergency_litres=float(data["emergency"].sum(axis=1).mean()),
                procurement_cost=data["procurement_cost"]))
            if name != "Expected-value":
                differences = data["cost"] - detail["Expected-value"]["cost"]
                dl, dh = mean_ci(differences)
                comparisons.append(dict(environment=environment, policy=name,
                    reference="Expected-value", mean_cost_difference=float(differences.mean()),
                    difference_ci_low=dl, difference_ci_high=dh))
    return dict(case=case, plans=plans, summary=pd.DataFrame(rows),
                comparisons=pd.DataFrame(comparisons), detail=detailed,
                settings=dict(train_n=train_n, test_n=test_n, seed=seed, child_seeds=seeds,
                              risk_weight=risk_weight, alpha=alpha))


def save_results(result: dict, directory: str | Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    case = result["case"]
    result["summary"].to_csv(out / "summary.csv", index=False)
    result["comparisons"].to_csv(out / "paired_comparisons.csv", index=False)
    quantities = []
    for name, plan in result["plans"].items():
        for i, supplier in enumerate(case.suppliers):
            for j, product in enumerate(case.products):
                quantities.append(dict(policy=name, supplier=supplier, product=product,
                                       order_litres=float(plan.quantities[i, j])))
    pd.DataFrame(quantities).to_csv(out / "procurement_plans.csv", index=False)
    # Sufficient per-replication outcomes for paired cost intervals and CVaR.
    replications = []
    for environment, detail in result["detail"].items():
        for name, data in detail.items():
            replications.append(pd.DataFrame(dict(environment=environment, policy=name,
                replication=np.arange(len(data["cost"])), cost=data["cost"],
                fill_rate=data["fill_rate"], shortage_litres=data["unmet"].sum(axis=1))))
    pd.concat(replications).to_csv(out / "replications.csv", index=False)
    config = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in asdict(case).items()}
    (out / "case_snapshot.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    code = Path(__file__).parent
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(code.glob("*.py"))}
    meta = dict(result["settings"], created_utc=datetime.now(timezone.utc).isoformat(),
                python=platform.python_version(),
                dependencies={k: version(k) for k in ("numpy", "scipy", "pandas", "matplotlib")},
                source_sha256=hashes,
                solver_status={k: v.status for k, v in result["plans"].items()},
                scenario_assumptions="Synthetic; independent one-week replications; fixed plans.")
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    names = list(result["plans"])
    short_names = ["Nominal", "Expected value", "Stochastic\nexpected cost", "Stochastic\nmean-CVaR"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    colors = ["#a1aaa5", "#658477", "#166c61", "#163c55"]
    for ax, env in zip(axes, ("Base", "Stress")):
        frame = result["summary"].query("environment == @env").set_index("policy").loc[names]
        ax.bar(np.arange(4), frame.mean_cost, color=colors)
        ax.errorbar(np.arange(4), frame.mean_cost,
            yerr=[frame.mean_cost-frame.mean_cost_ci_low, frame.mean_cost_ci_high-frame.mean_cost],
            fmt="none", ecolor="#202c29", capsize=4)
        ax.set_xticks(np.arange(4), short_names, fontsize=9)
        ax.set_title(f"{env} scenarios")
        ax.set_ylabel("Mean weekly cost (illustrative EUR)")
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    fig.suptitle("Supply Chain Decision Lab | Synthetic experiment", fontsize=14)
    fig.savefig(out / "cost_comparison.png", dpi=170)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    for name, label, color in zip(names, short_names, colors):
        losses = np.sort(result["detail"]["Base"][name]["cost"])
        ax.plot(losses, np.arange(1, len(losses)+1)/len(losses), label=label.replace("\n", " "), color=color)
    ax.set(xlabel="Weekly cost (illustrative EUR)", ylabel="Cumulative probability",
           title="Independent base scenarios | Entire cost distribution")
    ax.legend(fontsize=9); ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(out / "cost_distribution.png", dpi=170)
    plt.close(fig)
    lines = ["# Reproducible synthetic experiment", "",
             f"{result['settings']['train_n']} training scenarios; {result['settings']['test_n']} independent scenarios per evaluation environment.",
             "", "All amounts and companies are fictional. These are simulation outcomes, not observed commercial savings.", "",
             "| Environment | Policy | Mean cost | CVaR cost | Mean fill rate |", "|---|---|---:|---:|---:|"]
    for r in result["summary"].itertuples():
        lines.append(f"| {r.environment} | {r.policy} | {r.mean_cost:,.2f} | {r.cvar_cost:,.2f} | {100*r.mean_fill_rate:.2f}% |")
    lines += ["", "![Mean costs and 95% confidence intervals](cost_comparison.png)", "",
        "![Cost distributions](cost_distribution.png)", "", "## Interpretation", "",
        "Compare policies on the same evaluation scenarios. Negative paired cost differences favour the named policy over Expected-value. Intervals quantify Monte Carlo error conditional on the fitted plan and assumed generator; they do not capture model uncertainty or training-sample variability.",
        "", f"CVaR uses alpha={result['settings']['alpha']}; it is an empirical tail-cost estimate, with no confidence interval reported. The risk objective is mean cost + lambda × CVaR of total cost, with lambda={result['settings']['risk_weight']}.",
        "", "Stress evaluation increases demand by 20%, supplier failure probabilities by 50% (capped at 1), and regional-event probability twofold (capped at 1). Plans are not retrained on stress outcomes.",
        "", "Procurement budget constrains initial purchasing only; emergency and shortage costs are additional. See ../docs/METHODS.md for assumptions and mathematical specification."]
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/case.json")
    parser.add_argument("--output", default="results")
    parser.add_argument("--train-n", type=int, default=300)
    parser.add_argument("--test-n", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--risk-weight", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=0.95)
    args = parser.parse_args()
    result = run_experiment(load_case(args.config), args.train_n, args.test_n,
                            args.seed, args.risk_weight, args.alpha)
    save_results(result, args.output)
    print(result["summary"].to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
    print(f"\nSaved reproducible outputs to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
