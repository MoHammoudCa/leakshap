"""The LeakBench summary (Markdown) from the table of runs."""
from __future__ import annotations

import pandas as pd

from .run import LEAK_NAMES, PROXY_NOISE


def summarise(runs: pd.DataFrame, sweep: pd.DataFrame | None = None) -> str:
    lines = ["# LeakBench summary", "", f"{len(runs)} audits over {runs['dataset'].nunique()} datasets.", ""]

    lines += ["## Detection", "", "| Leak | Detected when planted | Flagged when not planted |", "| --- | --- | --- |"]
    for short in LEAK_NAMES:
        planted = runs[f"planted_{short}"] != ""
        if planted.any():
            tpr = runs.loc[planted, f"detected_{short}"].mean()
            fpr = runs.loc[~planted, f"detected_{short}"].mean()
            lines.append(f"| {LEAK_NAMES[short]} | {tpr:.0%} ({planted.sum()} runs) | {fpr:.0%} ({(~planted).sum()} runs) |")

    lines.append(f"| hidden_groups (never planted) | - | {runs['detected_hidden'].mean():.0%} ({len(runs)} runs) |")
    review = runs.groupby("dataset")["review_flags"].mean()
    lines += ["", "Genuine features also flagged as possible proxies (left for the user to review, never dropped): "
              + ", ".join(f"{d} {v:.1f}" for d, v in review.items()) + " per audit on average."]

    lines += ["", "## Ranking: strong leak gets the larger share", ""]
    for strong, weak in (("dup", "proxy"), ("proxy", "dup")):
        mask = (runs[f"planted_{strong}"] == "high") & (runs[f"planted_{weak}"] == "low")
        if mask.any():
            correct = (runs.loc[mask, f"shapley_{strong}"] > runs.loc[mask, f"shapley_{weak}"]).mean()
            lines.append(f"- {strong} strong, {weak} weak: correct ranking in {correct:.0%} of {mask.sum()} runs")

    lines += ["", "## Interactions", ""]
    for col in [c for c in runs.columns if c.startswith("interaction_")]:
        values = runs[col].dropna()
        if len(values):
            lines.append(f"- {col[12:]}: median {values.median():+.3f}, negative in {(values < 0).mean():.0%} of {len(values)} runs")

    multi = runs[runs["scenario"].str.count(r"\+") >= 1]
    lines += ["", "## Order dependence of one-at-a-time attribution", "",
              f"- Median largest change in a leak's credit across orders: {multi['order_spread'].median():.0%} of the total inflation "
              f"(90th percentile {multi['order_spread'].quantile(0.9):.0%}, {len(multi)} runs with 2+ leaks)",
              f"- Shapley values add up to the inflation in every run (largest gap {runs['efficiency_gap'].max():.1e})"]

    lines += ["", "## Inflation by scenario (mean over seeds)", "", "| Dataset | Scenario | Inflation | Corrected |", "| --- | --- | --- | --- |"]
    table = runs.groupby(["dataset", "scenario"])[["inflation", "corrected"]].mean().reset_index()
    for _, r in table.iterrows():
        lines.append(f"| {r['dataset']} | {r['scenario']} | {r['inflation']:+.3f} | {r['corrected']:.3f} |")
    if sweep is not None:
        lines += ["", "## Proxy detection by noise level (noise in units of the target's standard deviation)", "",
                  "| Dataset | " + " | ".join(str(n) for n in PROXY_NOISE) + " |",
                  "| --- |" + " --- |" * len(PROXY_NOISE)]
        table = sweep.groupby(["dataset", "noise"])["detected"].mean().unstack()
        for dataset, r in table.iterrows():
            lines.append(f"| {dataset} | " + " | ".join(f"{v:.0%}" for v in r) + " |")
    lines += ["", f"Median run time {runs['seconds'].median():.1f} s, at most {runs['model_fits'].max()} model fits per audit."]
    return "\n".join(lines)
