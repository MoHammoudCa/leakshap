"""What LeakDeflator's false alarms on clean data cost (Dr. Kadry's review, B12; WP10b plan, W7).

    python benchmarks/false_alarms.py      # writes results/paper/comparison/false_alarms.{csv,md}

In the tool comparison, LeakDeflator raised an alarm on some of the clean data cases (nothing planted). For
each of them this audits the same data again with the current code and records which check fired, on how many
rows or columns, and the estimated inflation with its interval: once as LeakBench audits (columns flagged for
review are left in, as a user who checks them would), and once in the worst case, where the user drops every
flagged column. A false alarm whose inflation is near zero changes no conclusion.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from leakbench.datasets import TARGET  # noqa: E402
from leakbench.plant import build  # noqa: E402

from leakdeflator import Audit  # noqa: E402

COMPARISON = HERE / "results" / "paper" / "comparison"
ROW_KEYS = {"exact_duplicates": "test_rows", "near_duplicates": "test_rows", "oversampling": "synthetic_rows"}


def clean_alarms(runs: pd.DataFrame) -> pd.DataFrame:
    """LeakDeflator's data cases with nothing planted where it raised an alarm."""
    mine = runs[(runs["tool"] == "leakdeflator") & (runs["kind"] == "data") & runs["planted"].isna()]
    return mine[mine["any_alarm"].astype(str).str.lower().isin(["true", "1"])]


def audit_case(dataset: str, seed: int, drop_flagged: bool, n_boot: int = 2000) -> dict:
    built = build(dataset, {}, seed)
    audit = Audit.from_files(built.data, split=built.split, target=TARGET, group_col=built.group_col,
                             time_col=built.time_col, seed=seed, task=built.task)
    findings = [f for f in audit.detect() if f.detected]
    audit.confirm_proxies(audit.flagged_columns() if drop_flagged else [])
    result = audit.quantify(n_boot=n_boot)
    sizes = []
    for f in findings:
        key = ROW_KEYS.get(f.leak_type)
        count = len(f.details.get(key, [])) if key else len(f.details.get("flagged", []))
        sizes.append(f"{f.leak_type} ({count} {'rows' if key else 'columns'})")
    low, high = result.inflation_ci if result.inflation_ci else (np.nan, np.nan)
    return {"fired": "; ".join(sizes) or "none", "metric": result.game.metric, "inflation": result.inflation,
            "ci_low": low, "ci_high": high}


def main() -> None:
    cases = clean_alarms(pd.read_csv(COMPARISON / "comparison_runs.csv"))
    rows = []
    for _, case in cases.iterrows():
        for drop in (False, True):
            rows.append({"dataset": case["dataset"], "seed": int(case["seed"]),
                         "flagged_columns_dropped": drop, "fired_in_comparison": case["detail"],
                         **audit_case(case["dataset"], int(case["seed"]), drop)})
    table = pd.DataFrame(rows)
    table.to_csv(COMPARISON / "false_alarms.csv", index=False)
    lines = ["# LeakDeflator's alarms on the clean data cases", "",
             f"{len(cases)} of the clean data cases of the comparison raised an alarm. Each is audited again with "
             "the current code: columns flagged for review left in (as LeakBench audits), and dropped (the worst "
             "case, a user who confirms every flag).", "",
             "| Dataset | Seed | Checks that fire now | Flagged columns dropped | Inflation (95% interval) |",
             "| --- | --- | --- | --- | --- |"]
    for _, r in table.iterrows():
        lines.append(f"| {r['dataset']} | {r['seed']} | {r['fired']} | {'yes' if r['flagged_columns_dropped'] else 'no'}"
                     f" | {r['inflation']:+.3f} ({r['ci_low']:+.3f} to {r['ci_high']:+.3f}) |")
    (COMPARISON / "false_alarms.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
