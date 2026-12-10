"""Leave-one-dataset-out choice of the two tuned thresholds (Dr. Kadry's review, A2; WP10b plan, W2).

The held-back seeds 200 to 209 are new random draws of the same ten datasets, not new data. Here each dataset
is held out in turn: the near-copy bar and the proxy rule's `alone_min` are chosen from fixed grids on the
other nine datasets' development seeds (0 to 9), by a rule fixed before any run, and judged on the held-out
dataset's seeds 200 to 209.

Rule (WP10b plan v1, decision P1): the grid value with the highest detection rate of the planted leak among
those whose false-flag rate is no higher than the shipped value's on the same nine datasets; ties go to the
value closest to the shipped one. False flags: near copies flagged in a run with none planted (share of
runs); for proxies, genuine columns flagged for review (mean per audit). The near-copy bar is chosen
separately for data with six or more numeric features and for data with fewer, as the tool does.
"""
from __future__ import annotations

import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from .configs import CONFIGS, tasks
from .raw import ALONE_GRID, NEAR_GRID, label, record

SHIPPED_NEAR = {"many": 0.10, "few": 0.05}
SHIPPED_ALONE = 0.50
MIN_FEATURES = 6
DEV, JUDGED = "paper", "detection"            # seeds 0-9 and 200-209


def _record(task):
    dataset, leaks, seed, natural = task
    return record(dataset, leaks, seed, natural)


def record_all(out: Path, jobs: int = 1, configs=(DEV, JUDGED), echo=print) -> pd.DataFrame:
    """The raw scores of every scenario of the development and judged configurations (detection only)."""
    rows = []
    todo = [(name, t) for name in configs for t in tasks(CONFIGS[name])]
    if jobs > 1:
        from .engine import _one_thread
        with ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_one_thread) as pool:
            futures = {pool.submit(_record, t): name for name, t in todo}
            for future in as_completed(futures):
                rows.append({"config": futures[future], **future.result()})
    else:
        for name, t in todo:
            rows.append({"config": name, **_record(t)})
    table = pd.DataFrame(rows).sort_values(["config", "dataset", "variant", "scenario", "seed"])
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "lodo_raw.csv", index=False)
    echo(f"{len(table)} audits recorded; offline rules reproduce the detectors in "
         f"{table['reproduced_near'].mean():.1%} (near) and {table['reproduced_proxy'].mean():.1%} (proxy)")
    return table


def group_of(n_numeric: int) -> str:
    return "many" if n_numeric >= MIN_FEATURES else "few"


def near_rates(runs: pd.DataFrame, bar) -> tuple[float, float]:
    """Detection (runs with planted near copies where any row is flagged) and false flags (runs without)."""
    col = f"near_any_{label(bar)}"
    planted, clean = runs[runs["planted_near"]], runs[~runs["planted_near"]]
    detect = planted[col].mean() if len(planted) else np.nan
    false = clean[col].mean() if len(clean) else np.nan
    return float(detect), float(false)


def proxy_rates(runs: pd.DataFrame, alone_min) -> tuple[float, float]:
    """Detection of the planted proxy and genuine columns flagged per audit (numeric targets only)."""
    runs = runs[runs["task"] == "regression"]
    planted = runs[runs["planted_proxy"]]
    detect = planted[f"proxy_found_{label(alone_min)}"].mean() if len(planted) else np.nan
    false = runs[f"proxy_review_{label(alone_min)}"].mean() if len(runs) else np.nan
    return float(detect), float(false)


def _distance(value, shipped) -> float:
    return abs((1.0 if value is None else value) - shipped)


def choose(runs: pd.DataFrame, grid, shipped, rates) -> tuple:
    """The rule of the module docstring. Returns (value, its detection, its false flags)."""
    _, shipped_false = rates(runs, shipped)
    best = None
    for value in grid:
        detect, false = rates(runs, value)
        if not np.isfinite(detect) or (np.isfinite(shipped_false) and false > shipped_false + 1e-12):
            continue
        candidate = (-detect, _distance(value, shipped))
        if best is None or candidate < best[0]:
            best = (candidate, value, detect, false)
    if best is None:
        detect, false = rates(runs, shipped)
        return shipped, detect, false
    return best[1], best[2], best[3]


def folds(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per held-out dataset: the values chosen without it and how they do on its judged seeds."""
    raw = raw.copy()
    raw["group"] = raw["n_numeric"].map(group_of)
    dev, judged = raw[raw["config"] == DEV], raw[raw["config"] == JUDGED]
    out = []
    for held in sorted(raw["dataset"].unique()):
        train, test = dev[dev["dataset"] != held], judged[judged["dataset"] == held]
        group = test["group"].iloc[0]
        bar, _, _ = choose(train[train["group"] == group], NEAR_GRID, SHIPPED_NEAR[group], near_rates)
        row = {"held_out": held, "group": group, "near_bar": bar, "shipped_bar": SHIPPED_NEAR[group]}
        row["near_detect"], row["near_false"] = near_rates(test, bar)
        row["near_detect_shipped"], row["near_false_shipped"] = near_rates(test, SHIPPED_NEAR[group])
        if test["task"].iloc[0] == "regression":
            alone, _, _ = choose(train, ALONE_GRID, SHIPPED_ALONE, proxy_rates)
            row["alone_min"] = label(alone)
            row["proxy_detect"], row["proxy_false"] = proxy_rates(test, alone)
            row["proxy_detect_shipped"], row["proxy_false_shipped"] = proxy_rates(test, SHIPPED_ALONE)
        else:
            row["alone_min"] = "n/a (classification)"
        out.append(row)
    return pd.DataFrame(out)


def reference(raw: pd.DataFrame) -> dict:
    """The same rule applied to all ten datasets' development seeds, for comparison with the shipped values."""
    raw = raw.copy()
    raw["group"] = raw["n_numeric"].map(group_of)
    dev = raw[raw["config"] == DEV]
    chosen = {}
    for group in ("many", "few"):
        runs = dev[dev["group"] == group]
        chosen[f"near_{group}"] = choose(runs, NEAR_GRID, SHIPPED_NEAR[group], near_rates)[0] if len(runs) else None
    chosen["alone_min"] = label(choose(dev, ALONE_GRID, SHIPPED_ALONE, proxy_rates)[0])
    return chosen


def changed_runs(raw: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Judged runs whose detection changes under their fold's values: these are audited again for coverage."""
    judged = raw[raw["config"] == JUDGED].merge(table[["held_out", "near_bar", "shipped_bar", "alone_min"]],
                                                left_on="dataset", right_on="held_out")
    keep = []
    for _, r in judged.iterrows():
        near_change = r[f"near_any_{label(r['near_bar'])}"] != r[f"near_any_{label(r['shipped_bar'])}"]
        proxy_change = (r["task"] == "regression"
                        and r[f"proxy_found_{r['alone_min']}"] != r[f"proxy_found_{label(SHIPPED_ALONE)}"])
        keep.append(bool(near_change or proxy_change))
    return judged[keep]


def summary(table: pd.DataFrame, ref: dict, raw: pd.DataFrame) -> str:
    lines = ["# Leave-one-dataset-out choice of the tuned thresholds", "",
             f"{(raw['config'] == DEV).sum()} development audits (seeds 0 to 9) and "
             f"{(raw['config'] == JUDGED).sum()} judged audits (seeds 200 to 209), detection only. The offline "
             f"rules reproduce the detectors' own decisions in {raw['reproduced_near'].mean():.1%} of audits "
             f"(near copies) and {raw['reproduced_proxy'].mean():.1%} (proxies).", "",
             "Rule, fixed before the run: the grid value with the highest detection among those with no more "
             "false flags than the shipped value on the nine training datasets; ties to the shipped value.", "",
             f"Same rule on all ten datasets: near bar {ref.get('near_many')} (six or more numeric features), "
             f"{ref.get('near_few') or 'not testable (every LeakBench dataset has six or more)'} (fewer); "
             f"alone_min {ref['alone_min']}. Shipped: 0.1, 0.05 and 0.5. The bar for fewer features was set on "
             "simulated data (WP9), not on LeakBench.", "",
             "| Held out | Near bar chosen (shipped) | Near detected, LODO / shipped | Near false flags, LODO / "
             "shipped | alone_min chosen | Proxy detected, LODO / shipped | Genuine columns flagged per audit, "
             "LODO / shipped |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    pct = lambda v: "" if not np.isfinite(v) else f"{v:.0%}"          # noqa: E731
    num = lambda v: "" if not np.isfinite(v) else f"{v:.2f}"          # noqa: E731
    for _, r in table.iterrows():
        proxy = r["alone_min"]
        lines.append(f"| {r['held_out']} | {r['near_bar']:g} ({r['shipped_bar']:g}) | {pct(r['near_detect'])} / "
                     f"{pct(r['near_detect_shipped'])} | {pct(r['near_false'])} / {pct(r['near_false_shipped'])} | "
                     f"{proxy} | {pct(r.get('proxy_detect', np.nan))} / {pct(r.get('proxy_detect_shipped', np.nan))}"
                     f" | {num(r.get('proxy_false', np.nan))} / {num(r.get('proxy_false_shipped', np.nan))} |")
    return "\n".join(lines) + "\n"


def write(raw: pd.DataFrame, out: Path) -> pd.DataFrame:
    table, ref = folds(raw), reference(raw)
    table.to_csv(out / "lodo_folds.csv", index=False)
    (out / "lodo_reference.json").write_text(json.dumps(ref, indent=1, default=str), encoding="utf-8")
    (out / "lodo_summary.md").write_text(summary(table, ref, raw), encoding="utf-8")
    return table


def leaks_of(scenario: str) -> dict:
    """The planted leaks of a scenario name ("dup:high+group:high" or "clean")."""
    if scenario == "clean":
        return {}
    return dict(part.split(":") for part in scenario.split("+"))


def _rerun(args):
    from .run import run_one
    (dataset, scenario, seed, natural), near_bar, alone_min, n_boot, n_repeats = args
    alone = None if alone_min == "off" else float(alone_min) if alone_min[0].isdigit() else 0.50
    return run_one(dataset, leaks_of(scenario), int(seed), n_boot, natural=natural, n_repeats=n_repeats,
                   near_ratio=float(near_bar), alone_min=alone)


def requantify(raw: pd.DataFrame, table: pd.DataFrame, judged_runs: Path, out: Path, jobs: int = 1,
               echo=print) -> str:
    """Audit again, with their fold's values, the judged runs whose detection changes; then compare coverage
    with the shipped values over every judged run with a planted leak."""
    changed = changed_runs(raw, table)
    config = CONFIGS[JUDGED]
    todo = [((r["dataset"], r["scenario"], r["seed"], r["variant"] == "natural"), r["near_bar"], r["alone_min"],
             config["n_boot"], config["n_repeats"]) for _, r in changed.iterrows()]
    echo(f"{len(todo)} judged runs change detection under their fold's values; auditing them again")
    rows = []
    if jobs > 1 and len(todo) > 1:
        from .engine import _one_thread
        with ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_one_thread) as pool:
            rows = [f.result() for f in as_completed([pool.submit(_rerun, t) for t in todo])]
    else:
        rows = [_rerun(t) for t in todo]
    redone = pd.DataFrame(rows)
    redone.to_csv(out / "lodo_reaudited.csv", index=False)

    from .report import every_leak_found, planted_leaks

    shipped = pd.read_csv(judged_runs)
    keys = ["dataset", "variant", "scenario", "seed"]
    lodo_runs = shipped.set_index(keys)
    if len(redone):
        lodo_runs.update(redone.set_index(keys)[["covered", "inflation", "recovery_error"]])
    lodo_runs = lodo_runs.reset_index()

    def coverage(runs: pd.DataFrame) -> tuple[float, float]:
        runs = runs[runs["variant"] == "clean"]                 # as the LeakBench summary counts them
        leaky = runs[planted_leaks(runs)]
        found = every_leak_found(leaky)
        return float(leaky[found]["covered"].mean()), float(leaky["covered"].mean())

    (lodo_found, lodo_all), (ship_found, ship_all) = coverage(lodo_runs), coverage(shipped)
    n_leaky = int(planted_leaks(shipped[shipped["variant"] == "clean"]).sum())
    if len(redone) == 0:
        verdict = ("No judged run changes detection under its fold's values, so coverage is the shipped "
                   f"values' by construction: {ship_found:.1%} of runs when every leak is found and {ship_all:.1%} "
                   f"over all {n_leaky} runs with a planted leak.")
    else:
        verdict = (f"{len(redone)} of {n_leaky} judged runs with a planted leak changed detection and were audited "
                   f"again. The 95% interval holds the true inflation in {lodo_found:.1%} of runs when every leak "
                   f"is found and {lodo_all:.1%} over all runs with the leave-one-dataset-out values, against "
                   f"{ship_found:.1%} and {ship_all:.1%} with the shipped values.")
    text = f"\n## Coverage with the thresholds chosen without each dataset\n\n{verdict}\n"
    with (out / "lodo_summary.md").open("a", encoding="utf-8") as handle:
        handle.write(text)
    return text
