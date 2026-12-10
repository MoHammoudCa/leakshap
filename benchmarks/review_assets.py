"""The tables that answer Dr. Kadry's review of Report Draft 1, from the committed results (WP10b plan).

    python benchmarks/review_assets.py     # writes results/review/review_tables.md

Nothing here is edited by hand: each table is computed from a committed results file, so the report's
numbers can be checked and rebuilt after the final run.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from leakbench.report import every_leak_found, planted_leaks  # noqa: E402

RESULTS = HERE / "results"
EXAMPLE = HERE.parent / "examples" / "parkinsons" / "grouped_cv.md"


def _clean(runs: pd.DataFrame) -> pd.DataFrame:
    return runs[runs["variant"] == "clean"] if "variant" in runs.columns else runs


def population_table(runs: pd.DataFrame) -> list[str]:
    """W1: each row filter's effect against removing as many random unflagged test rows."""
    runs = _clean(runs)
    lines = ["## Removing flagged rows against removing random rows (review A1)", "",
             "For every audit where a row filter removed test rows: the inflation it removed, and the band (2.5% "
             "to 97.5%) of what removing as many random unflagged test rows does to the same predictions.", "",
             "| Filter | Audits | Median effect | Median of the random band's upper end | Effect beyond the band |",
             "| --- | --- | --- | --- | --- |"]
    finite = lambda frame, col: np.isfinite(pd.to_numeric(frame[col], errors="coerce"))  # noqa: E731
    for short, name in (("dup", "Exact duplicates"), ("near", "Near copies")):
        if f"effect_{short}" not in runs.columns:
            continue
        part = runs[finite(runs, f"effect_{short}") & finite(runs, f"control_high_{short}")]
        if part.empty:
            continue
        beyond = (part[f"effect_{short}"] > part[f"control_high_{short}"]).mean()
        lines.append(f"| {name} | {len(part)} | {part[f'effect_{short}'].median():+.3f} | "
                     f"{part[f'control_high_{short}'].median():+.3f} | {beyond:.0%} |")
    split = runs[finite(runs, "truth_split_sd")] if "truth_split_sd" in runs.columns else runs.iloc[:0]
    if len(split):
        lines += ["", f"Re-splits ({len(split)} audits with a group or hidden-group leak): the clean score varies "
                  f"from one leak-free split to the next with a median standard deviation of "
                  f"{split['truth_split_sd'].median():.3f}, against a median estimated inflation of "
                  f"{split['inflation'].median():+.3f}; the truth averages 10 such splits."]
    return lines


def lodo_table(folds: pd.DataFrame, reference: dict) -> list[str]:
    """W2: the thresholds chosen without each dataset."""
    same_near = (folds["near_bar"] == folds["shipped_bar"]).sum()
    regression = folds[~folds["alone_min"].astype(str).str.startswith("n/a")]
    same_alone = (regression["alone_min"].astype(str) == "0.5").sum()
    return ["## Thresholds chosen by leaving one dataset out (review A2)", "",
            f"With each of the 10 datasets held out in turn, the rule fixed before the run chose the shipped near-copy "
            f"bar in {same_near} of 10 folds and the shipped proxy rule (alone_min 0.5) in {same_alone} of "
            f"{len(regression)} folds with a numeric target. On all ten datasets together it chooses "
            f"{reference.get('near_many')} and {reference.get('alone_min')}, the shipped values. Details: "
            "`results/lodo/lodo_summary.md`."]


def coverage(runs: pd.DataFrame) -> tuple[int, float, float, float]:
    runs = _clean(runs)
    leaky = runs[planted_leaks(runs)]
    found = every_leak_found(leaky)
    return (len(leaky), float(leaky[found]["recovery_error"].abs().median()), float(leaky[found]["covered"].mean()),
            float(leaky["covered"].mean()))


def models_table(boosting: pd.DataFrame, linear: pd.DataFrame) -> list[str]:
    """W3: the same judged runs with a second model family, for the audit and the truth."""
    lines = ["## A second model family (review A3)", "",
             "| Reference model | Runs with a planted leak | Median error, every leak found | Coverage, every leak "
             "found | Coverage, all runs |", "| --- | --- | --- | --- | --- |"]
    for name, runs in (("Gradient boosting (shipped)", boosting), ("Linear (Ridge, logistic regression)", linear)):
        n, err, found, every = coverage(runs)
        lines.append(f"| {name} | {n} | {err:.3f} | {found:.1%} | {every:.1%} |")
    keys = ["dataset", "variant", "scenario", "seed"]
    both = _clean(boosting).merge(_clean(linear), on=keys, suffixes=("_b", "_l"))
    both = both[planted_leaks(both.rename(columns=lambda c: c[:-2] if c.endswith("_b") else c))]
    if len(both):
        rho = both["true_inflation_b"].corr(both["true_inflation_l"], method="spearman")
        gap = (both["true_inflation_b"] - both["true_inflation_l"]).abs().median()
        lines += ["", f"True inflation of the same {len(both)} scenarios under the two families: Spearman correlation "
                  f"{rho:.2f}, median absolute difference {gap:.3f}. Inflation depends on the model, so each "
                  "family is judged against its own truth."]
    return lines


def runtime_table(table: pd.DataFrame) -> list[str]:
    lines = ["## Run time by number of leaks (review A5)", "",
             "Synthetic dataset, the tool's defaults (2,000 bootstrap samples, 5 seed repeats), median of three "
             "audits, one process on a two-core machine.", "",
             "| Leaks planted | Players (leaks found) | Combinations scored | Model fits per split | Seconds |",
             "| --- | --- | --- | --- | --- |"]
    for _, r in table.iterrows():
        lines.append(f"| {r['leaks_planted']} | {r['players']} | {r['combinations']} | {r['model_fits_per_split']} | "
                     f"{r['median_seconds']:.0f} |")
    return lines


def false_alarm_lines(table: pd.DataFrame) -> list[str]:
    plain = table[~table["flagged_columns_dropped"]]
    worst = table[table["flagged_columns_dropped"]]
    return ["## False alarms on clean cases (review B12)", "",
            f"{len(plain)} clean cases raised an alarm. Inflation as audited: largest "
            f"{plain['inflation'].abs().max():.3f}; if the user dropped every flagged column: largest "
            f"{worst['inflation'].abs().max():.3f}. Details: `results/paper/comparison/false_alarms.md`."]


def build() -> str:
    parts = ["# Tables for Dr. Kadry's review of Report Draft 1", "",
             "Written by `benchmarks/review_assets.py` from the committed results; not edited by hand.", ""]
    detection = pd.read_csv(RESULTS / "detection" / "leakbench_runs.csv")
    parts += population_table(detection) + [""]
    lodo = RESULTS / "lodo"
    if (lodo / "lodo_folds.csv").exists():
        import json
        parts += lodo_table(pd.read_csv(lodo / "lodo_folds.csv"),
                            json.loads((lodo / "lodo_reference.json").read_text(encoding="utf-8"))) + [""]
    linear = RESULTS / "detection_linear" / "leakbench_runs.csv"
    if linear.exists():
        parts += models_table(detection, pd.read_csv(linear)) + [""]
    if (RESULTS / "runtime" / "runtime.csv").exists():
        parts += runtime_table(pd.read_csv(RESULTS / "runtime" / "runtime.csv")) + [""]
    alarms = RESULTS / "paper" / "comparison" / "false_alarms.csv"
    if alarms.exists():
        parts += false_alarm_lines(pd.read_csv(alarms)) + [""]
    if EXAMPLE.exists():
        parts += ["## Parkinson's example by grouped cross-validation (review A4, B14)", "",
                  *EXAMPLE.read_text(encoding="utf-8").splitlines()[2:], ""]
    return "\n".join(parts)


def main() -> None:
    out = RESULTS / "review"
    out.mkdir(parents=True, exist_ok=True)
    text = build()
    (out / "review_tables.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
