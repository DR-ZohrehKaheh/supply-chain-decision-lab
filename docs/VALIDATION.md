# Validation record — version 0.1.0

## Reproduce the checks

From the repository root in a fresh Python 3.12 virtual environment, run the following commands. The separate output directory keeps the original reference results intact.

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m pytest -q
python scripts/validate_epigraph.py
python -m supply_lab.experiment --output rerun
python -m streamlit run app.py
```

## GitHub verification (56 tests)

All 56 tests passed on Windows with Python 3.12.14 and the pinned dependencies. The suite includes a regression test for reading the purchasing budget on initial load and after a change to the case file. The dashboard plots mean cost and CVaR side by side.

All four plans reached optimal status. Across the four exported CSV files, including 40,000 policy outcomes, the largest absolute difference from the reference run was below 4 × 10⁻¹¹. The separate 120-instance audit had a maximum objective difference of 1.82 × 10⁻¹².

## Original reference run (55 tests)

- Installed the local package successfully with `python -m pip install -e . --no-deps`.
- Ran the full default experiment: four policies; 300 planning scenarios; 5,000 base and 5,000 stress evaluation scenarios. All four optimisation solves returned an optimal status.
- All 55 tests available at the time passed in 4.23 seconds. The GitHub suite above also includes the dashboard budget regression test.
- Tested the Streamlit application with AppTest: initial rendering produced no application exceptions; changing the purchasing budget from EUR 18,000 to EUR 8,000 and the CVaR weight from 0.5 to 1.0 recomputed feasible plans; stress selection and policy inspection worked.
- Checked fixed-seed end-to-end repeatability and reconstruction of exported statistics from replication outcomes.
- Inspected the generated comparison chart for readable labels and intact layout.
- Verified saved computation-source hashes against the delivered source.
- Installed the delivered dependency requirements in an isolated virtual environment, installed the extracted local package, and ran `pip check`: no broken requirements.
- Re-executed the full default experiment in that environment. Every numeric value in summary, paired-comparison, procurement-plan and replication CSVs matched the delivered outputs exactly.
- Checked configuration reload and error recovery: changing case data invalidates cached and displayed results, invalid JSON displays an error without stale result tables, and restoring valid data recovers the application.
- Started the local Streamlit server and verified its health endpoint returned HTTP 200 with `ok`.
- Validated `CITATION.cff` against the official CFF 1.2.0 JSON schema.
- Compared **120 additional multi-supplier, multi-product problems** against a separate piecewise-linear epigraph formulation. All objectives matched, with maximum absolute difference **1.82e-12**. The independent calculation also checked scenario losses and exact sorted-tail CVaR.

The core tests include independently known deterministic and CVaR solutions, nonanticipativity, budget/capacity constraints, mass balance, failure scenarios, exact tail calculations, invalid inputs and generator moments. The [mathematical checks](INDEPENDENT_REVIEW.md) list the expected solutions and numerical tolerances.

Run `python scripts/validate_epigraph.py` to compare the two formulations. The [audit results](../results/epigraph_audit.json) list the individual cases. It expresses each product's recourse as the maximum of three affine costs, independently of the production model's inventory-balance variables. Both formulations use HiGHS; this tests the mathematical construction and calculations, not a second solver implementation.

## Reference environment

Python 3.12.16; NumPy 2.3.5; SciPy 1.17.0; pandas 2.2.3; Matplotlib 3.10.8; Streamlit 1.68.0; pytest 9.2.0. Exact top-level versions are listed in `requirements.txt`; run-specific seeds and solver status are recorded in `results/run_metadata.json`.

## Verification scope

This verifies the supplied synthetic experiment and tested cases. Simulation confidence intervals condition on fixed plans and the chosen generator. The default CVaR optimisation tail contains the equivalent of 15 training scenarios; stability across alternative training sets is not established by the reported mean intervals.

The dashboard checks use Streamlit AppTest. They cover application behaviour and do not assess browser layout. The [GitHub Actions workflow](../.github/workflows/checks.yml) runs the tests and a short experiment on pushes and pull requests.
