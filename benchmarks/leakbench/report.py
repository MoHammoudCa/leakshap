"""The LeakBench summary (Markdown) from the table of runs."""
from __future__ import annotations

import pandas as pd

from .run import LEAK_NAMES, NEAR_NOISE_LEVELS, NEW_LEAK_LEVELS, NEW_LEAK_NAMES, PROXY_NOISE

CONTROLS = {"id": "record numbers in random order", "missing": "cells emptied at random",
            "tenc": "an encoding computed from training rows only"}
LEVEL_NAMES = {"id": "noise in the record order", "missing": "gap between the shares of empty cells",
               "tenc": "rows per category"}


def _rate(values: pd.Series) -> str:
    values = values.dropna()
    return f"{values.astype(float).mean():.0%} ({len(values)})" if len(values) else "-"


def planted_leaks(runs: pd.DataFrame) -> pd.Series:
    """True for runs with at least one planted leak (a control is a harmless look-alike, not a leak)."""
    shorts = [s for s in [*LEAK_NAMES, *NEW_LEAK_NAMES] if f"planted_{s}" in runs.columns]
    return pd.concat([~runs[f"planted_{s}"].fillna("").isin(["", "control"]) for s in shorts], axis=1).any(axis=1)


def every_leak_found(runs: pd.DataFrame) -> pd.Series:
    """True for runs where every planted leak was flagged.

    A planted column counts as found when its own check flags it or another column check does: either way
    the benchmark confirms it, the column is dropped and the score is measured again.
    """
    found = pd.Series(True, index=runs.index)
    for short in [*LEAK_NAMES, *NEW_LEAK_NAMES]:
        if f"planted_{short}" not in runs.columns:
            continue
        planted = ~runs[f"planted_{short}"].fillna("").isin(["", "control"])
        flagged = runs[f"detected_{short}"].fillna(False).astype(bool)
        if f"caught_by_{short}" in runs.columns:
            flagged = flagged | (runs[f"caught_by_{short}"].fillna("") != "")
        found &= ~planted | flagged
    return found


def found_and_missed(runs: pd.DataFrame) -> list[str]:
    """The recovery of the true inflation, for runs where every leak was found and for runs where one was missed."""
    leaky = runs[planted_leaks(runs)]
    if leaky.empty:
        return []
    found = every_leak_found(leaky)
    lines = ["", "## Recovery, found and missed apart", "",
             "A missed leak cannot be measured: its share of the inflation is reported as zero. The first row shows "
             "how well the tool measures the leaks it finds, the second what a miss costs, the third both together.", "",
             "| Runs | Number | Median abs. error | Coverage | Coverage, one split |", "| --- | --- | --- | --- | --- |"]
    for label, part in (("Every planted leak detected", leaky[found]), ("A planted leak missed", leaky[~found]),
                        ("All runs with a planted leak", leaky)):
        if len(part):
            lines.append(f"| {label} | {len(part)} | {part['recovery_error'].abs().median():.3f} | "
                         f"{part['covered'].mean():.1%} | {part['covered_single_split'].mean():.1%} |")
        else:
            lines.append(f"| {label} | 0 | - | - | - |")
    return lines


def measured_before_fixing(runs: pd.DataFrame) -> list[str]:
    """How many planted rows each row check found, and what the planted proxy scores (newer results only)."""
    lines = []
    shorts = [s for s in ("dup", "near", "smote") if f"rows_planted_{s}" in runs.columns]
    rows = []
    for short in shorts:
        planted = runs[runs[f"rows_planted_{short}"] > 0]
        for dataset, g in planted.groupby("dataset", sort=False):
            share = (g[f"rows_found_{short}"] / g[f"rows_planted_{short}"]).median()
            rows.append(f"| {LEAK_NAMES[short]} | {dataset} | {len(g)} | {share:.0%} | "
                        f"{g[f'rows_other_{short}'].median():.0f} |")
    if rows:
        lines += ["", "## Planted rows found", "",
                  "A check can raise its flag on a few rows and still miss most of what was planted. Found: the share "
                  "of the planted rows that the leak's own check flagged (median over runs). Other rows: rows it "
                  "flagged that were not planted for it (median).", "",
                  "| Leak | Dataset | Runs | Planted rows found | Other rows flagged |", "| --- | --- | --- | --- | --- |",
                  *rows]
    if "proxy_alone" in runs.columns and runs["proxy_alone"].notna().any():
        single = runs[(runs["scenario"].str.startswith("proxy:")) & runs["proxy_alone"].notna()]
        lines += ["", "## The planted proxy: alone, with it, without it", "",
                  "Scenarios with the proxy as the only planted leak. Alone: the planted column scored on its own. "
                  "With it: all features together. Without it: all the other features. Medians over runs, all "
                  "measured as the proxy check measures (training rows, its folds).", "",
                  "| Dataset | Runs | Found | Alone | With it | Without it |", "| --- | --- | --- | --- | --- | --- |"]
        for dataset, g in single.groupby("dataset", sort=False):
            lines.append(f"| {dataset} | {len(g)} | {_rate(g['detected_proxy'])} | {g['proxy_alone'].median():.3f} | "
                         f"{g['proxy_full'].median():.3f} | {g['proxy_without'].median():.3f} |")
    return lines


def single_leak(runs: pd.DataFrame) -> pd.Series:
    """The leak of a one-leak scenario, '' for the clean scenario and '+' for several leaks.

    A control (a harmless look-alike) has nothing to recover and is left out like the clean scenario.
    """
    def name(scenario: str) -> str:
        if scenario == "clean" or scenario.endswith(":control"):
            return ""
        return "+" if "+" in scenario else scenario.split(":")[0]

    return runs["scenario"].map(name)


def new_leak_tables(runs: pd.DataFrame, sweep: pd.DataFrame | None) -> list[str]:
    """Detection of the ID, missingness and target-encoding leaks, their controls and their sweep."""
    shorts = [s for s in NEW_LEAK_NAMES if f"planted_{s}" in runs.columns and (runs[f"planted_{s}"] != "").any()]
    if not shorts:
        return []

    def rate(mask, values) -> str:
        return f"{values[mask].mean():.0%} ({int(mask.sum())} runs)" if mask.any() else "-"

    lines = ["", "## ID, missingness and target-encoding leaks", "",
             "Detected: the planted column is flagged by its own check. Caught elsewhere: another column check "
             "flagged it, so it could still be dropped. Other columns: genuine columns the check flagged, per audit.", "",
             "| Leak | Detected, strong | Detected, weak | Caught elsewhere | Other columns flagged |",
             "| --- | --- | --- | --- | --- |"]
    for short in shorts:
        level, found = runs[f"planted_{short}"], runs[f"detected_{short}"].astype(bool)
        planted = level.isin(["low", "high"])
        elsewhere = planted & ~found & (runs[f"caught_by_{short}"].fillna("") != "")
        lines.append(f"| {NEW_LEAK_NAMES[short]} | {rate(level == 'high', found)} | {rate(level == 'low', found)} | "
                     f"{elsewhere[planted].mean():.0%} | {runs[f'other_flags_{short}'].mean():.2f} |")
    by_dataset = runs.groupby("dataset", sort=False)[[f"other_flags_{s}" for s in shorts]].mean()
    noisy = by_dataset[(by_dataset > 0).any(axis=1)]
    if len(noisy):
        lines += ["", "Genuine columns flagged per audit, by dataset: " + "; ".join(
            f"{dataset} " + ", ".join(f"{NEW_LEAK_NAMES[s]} {r[f'other_flags_{s}']:.1f}" for s in shorts
                                      if r[f"other_flags_{s}"] > 0) for dataset, r in noisy.iterrows()) + "."]

    lines += ["", "## Controls", "",
              "Harmless look-alikes that must not be flagged. Score change: the control's score minus its clean "
              "twin's (median), which shows what the look-alike column itself does to the model.", "",
              "| Check | Control flagged | Control | Score change |", "| --- | --- | --- | --- |"]
    for short in shorts:
        control = runs[f"planted_{short}"] == "control"
        flagged = runs[f"caught_by_{short}"].fillna("") != ""
        change = runs.loc[control, "true_inflation"].median() if control.any() else float("nan")
        lines.append(f"| {NEW_LEAK_NAMES[short]} | {rate(control, flagged)} | {CONTROLS[short]} | {change:+.3f} |")

    if sweep is not None and len(sweep):
        lines += ["", "## Detection as the new leaks get weaker", ""]
        for short in shorts:
            part = sweep[sweep["leak"] == short]
            levels = NEW_LEAK_LEVELS[short]
            table = part.groupby(["dataset", "level"])["detected"].mean().unstack()
            lines += [f"{NEW_LEAK_NAMES[short]}, by {LEVEL_NAMES[short]}:", "",
                      "| Dataset | " + " | ".join(str(v) for v in levels) + " |", "| --- |" + " --- |" * len(levels)]
            lines += [f"| {dataset} | " + " | ".join(f"{r[v]:.0%}" for v in levels) + " |" for dataset, r in table.iterrows()]
            lines.append("")
    return lines


def near_sweep_table(sweep: pd.DataFrame | None) -> list[str]:
    """The share of planted near copies found at each noise level, rows pooled over the seeds."""
    if sweep is None or not len(sweep):
        return []
    levels = [level for level in NEAR_NOISE_LEVELS if level in set(sweep["noise"])]
    totals = sweep.groupby(["dataset", "noise"], sort=False)[["planted", "found"]].sum()
    share = (totals["found"] / totals["planted"]).unstack()
    lines = ["", "## Near copies found as their noise grows", "",
             "Noise as a share of each numeric feature's spread. The share of planted copies found, over all "
             "seeds.", "",
             "| Dataset | " + " | ".join(str(level) for level in levels) + " |", "| --- |" + " --- |" * len(levels)]
    lines += [f"| {dataset} | " + " | ".join(f"{r[level]:.0%}" for level in levels) + " |"
              for dataset, r in share.iterrows()]
    other = int(sweep["other"].sum())
    runs = int((sweep["other"] > 0).sum())
    lines += ["", f"{other} ordinary row{'' if other == 1 else 's'} flagged as a near copy, in {runs} of "
                  f"{len(sweep)} sweep runs."]
    return lines


def interaction_table(runs: pd.DataFrame) -> list[str]:
    """True vs estimated interaction between the natural leak and a planted one.

    Leaky scores: L0 the clean twin, Ln the natural leak alone, Lp the planted leak alone, Lnp both.
    The true interaction of the two leaks' gains is Ln + Lp - L0 - Lnp, the same second difference
    the Shapley interaction index takes over fixes when they are the only two players.
    """
    natural = runs[runs["variant"] == "natural"]
    clean = runs[runs["variant"] == "clean"]
    if natural.empty:
        return []
    lines = ["", "## Interaction experiment: a natural leak kept, a second leak planted on top", "",
             "| Dataset | Planted | Natural leak flagged | True interaction | Estimated | Error | Runs |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    index = ["dataset", "seed"]
    ln = natural[natural["scenario"] == "clean"].set_index(index)["leaky"]
    l0 = clean[clean["scenario"] == "clean"].set_index(index).eval("leaky - true_inflation")
    for (dataset, scenario), group in natural[natural["scenario"] != "clean"].groupby(["dataset", "scenario"]):
        g = group.set_index(index)
        lp = clean[clean["scenario"] == scenario].set_index(index)["leaky"]
        true = (ln + lp - l0 - g["leaky"]).dropna()
        cols = [c for c in g.columns if c.startswith("interaction_") and "target_proxy" in c]
        estimated = g[cols].sum(axis=1, min_count=1).reindex(true.index)
        flagged = (g["detected_natural"].fillna("") != "").mean()
        lines.append(f"| {dataset} | {scenario} | {flagged:.0%} | {true.mean():+.3f} | {estimated.mean():+.3f} | "
                     f"{(estimated - true).abs().median():.3f} | {len(true)} |")
    lines.append("")
    lines.append("Error: median absolute difference over seeds. A negative interaction means fixing either leak "
                 "alone already removes part of what the other inflates.")
    return lines


def summarise(runs: pd.DataFrame, sweep: pd.DataFrame | None = None, new_sweep: pd.DataFrame | None = None,
              near_sweep: pd.DataFrame | None = None) -> str:
    if "variant" not in runs.columns:
        runs = runs.assign(variant="clean")
    all_runs = runs
    runs = runs[runs["variant"] == "clean"]
    lines = ["# LeakBench summary", "", f"{len(all_runs)} audits over {runs['dataset'].nunique()} datasets.", ""]

    lines += ["## Detection", "", "| Leak | Detected when planted | Flagged when not planted |", "| --- | --- | --- |"]
    for short in LEAK_NAMES:
        planted = runs[f"planted_{short}"] != ""
        if planted.any():
            tpr = runs.loc[planted, f"detected_{short}"].mean()
            fpr = runs.loc[~planted, f"detected_{short}"].mean()
            lines.append(f"| {LEAK_NAMES[short]} | {tpr:.0%} ({planted.sum()} runs) | {fpr:.0%} ({(~planted).sum()} runs) |")
    review = runs.groupby("dataset")["review_flags"].mean()
    lines += ["", "Genuine features also flagged as possible proxies (left for the user to review, never dropped): "
              + ", ".join(f"{d} {v:.1f}" for d, v in review.items()) + " per audit on average."]

    lines += new_leak_tables(runs, new_sweep)

    base = runs[runs["scenario"] == "clean"]
    lines += ["", "## Clean bases (nothing planted)", "",
              "| Dataset | Score | Leaks flagged | Reported inflation |", "| --- | --- | --- | --- |"]
    for dataset, g in base.groupby("dataset", sort=False):
        flags = sorted({short for short in LEAK_NAMES for v in g[f"detected_{short}"] if v})
        lines.append(f"| {dataset} | {g['leaky'].mean():.3f} | {', '.join(flags) or 'none'} | "
                     f"{g['inflation'].abs().max():.3f} (largest) |")

    leak = single_leak(runs)
    lines += ["", "## Recovery of the true inflation", "",
              "True inflation = leaky score minus the clean twin's score (the average of several leak-free "
              "splits for leaks fixed by a new split). Coverage: share of runs whose interval contains it.", "",
              "| Planted | Runs | Median abs. error | Coverage | Coverage, one split | Interval |",
              "| --- | --- | --- | --- | --- | --- |"]
    for name, g in runs[leak != ""].groupby(leak[leak != ""].replace("+", "several")):
        methods = ", ".join(sorted(set(g["ci_method"].dropna().astype(str)) - {""})) or "-"
        lines.append(f"| {name} | {len(g)} | {g['recovery_error'].abs().median():.3f} | {_rate(g['covered'])} | "
                     f"{_rate(g['covered_single_split'])} | {methods} |")

    lines += found_and_missed(runs)
    lines += measured_before_fixing(runs)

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
    if len(multi):
        lines += ["", "## Order dependence of one-at-a-time attribution", "",
                  f"- Median largest change in a leak's credit across orders: {multi['order_spread'].median():.0%} of the total inflation "
                  f"(90th percentile {multi['order_spread'].quantile(0.9):.0%}, {len(multi)} runs with 2+ leaks)"]
    lines.append(f"- Shapley values add up to the inflation in every run (largest gap {runs['efficiency_gap'].max():.1e})")
    lines += interaction_table(all_runs)

    lines += ["", "## Inflation by scenario (mean over seeds)", "",
              "| Dataset | Scenario | Inflation | True inflation | Corrected |", "| --- | --- | --- | --- | --- |"]
    table = runs.groupby(["dataset", "scenario"], sort=False)[["inflation", "true_inflation", "corrected"]].mean().reset_index()
    for _, r in table.iterrows():
        lines.append(f"| {r['dataset']} | {r['scenario']} | {r['inflation']:+.3f} | {r['true_inflation']:+.3f} | {r['corrected']:.3f} |")
    if sweep is not None:
        lines += ["", "## Proxy detection by noise level (noise in units of the target's standard deviation)", "",
                  "| Dataset | " + " | ".join(str(n) for n in PROXY_NOISE) + " |",
                  "| --- |" + " --- |" * len(PROXY_NOISE)]
        table = sweep.groupby(["dataset", "noise"])["detected"].mean().unstack()
        for dataset, r in table.iterrows():
            lines.append(f"| {dataset} | " + " | ".join(f"{v:.0%}" for v in r) + " |")
    lines += near_sweep_table(near_sweep)
    lines += ["", f"Median run time {all_runs['seconds'].median():.1f} s, at most {all_runs['model_fits'].max()} model fits per audit."]
    return "\n".join(lines)
