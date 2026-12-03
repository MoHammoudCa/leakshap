"""LeakBench: plant leaks of known strength in clean public datasets and audit them.

Run from the repository root:  python benchmarks/leakbench.py [--seeds 5] [--quick]
Writes benchmarks/results/leakbench_runs.csv and benchmarks/results/leakbench_summary.md.
"""
from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, make_classification
from sklearn.neighbors import NearestNeighbors

from leakdeflator import Audit

RESULTS = Path(__file__).parent / "results"
LEAK_NAMES = {"dup": "exact_duplicates", "group": "group_leakage", "proxy": "target_proxy", "smote": "oversampling"}
STRENGTH = {
    "dup": {"low": 0.10, "high": 0.40},
    "group": {"low": 3, "high": 8},
    "proxy": {"low": 1.5, "high": 0.4},
    "smote": {"low": 0.5, "high": 1.0},
}


def load(name: str) -> tuple[pd.DataFrame, pd.Series, str]:
    if name == "breast_cancer":
        X, y = load_breast_cancer(return_X_y=True, as_frame=True)
        return X, y, "binary"
    if name == "digits":
        X, y = load_digits(return_X_y=True, as_frame=True)
        return X.loc[:, X.std() > 0], (y >= 5).astype(int), "binary"
    if name == "diabetes":
        X, y = load_diabetes(return_X_y=True, as_frame=True)
        return X, y, "regression"
    X, y = make_classification(n_samples=1500, n_features=10, n_informative=5, weights=[0.85], random_state=0)
    return pd.DataFrame(X, columns=[f"f{i}" for i in range(10)]), pd.Series(y), "binary"


def smote(X: np.ndarray, n_new: int, rng, k: int = 5) -> np.ndarray:
    neighbours = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)[1][:, 1:]
    base = rng.integers(0, len(X), n_new)
    partner = neighbours[base, rng.integers(0, k, n_new)]
    return X[base] + rng.uniform(size=(n_new, 1)) * (X[partner] - X[base])


def build(dataset: str, leaks: dict, seed: int, n_base: int = 500):
    """Return (data, split labels, group column) with the given leaks planted."""
    rng = np.random.default_rng(seed)
    X, y, task = load(dataset)
    keep = rng.choice(len(X), size=min(n_base, len(X)), replace=False)
    data = X.iloc[keep].reset_index(drop=True).astype(float)
    data["y"] = y.iloc[keep].to_numpy()
    data["entity"] = np.arange(len(data))

    if "group" in leaks:
        repeats = STRENGTH["group"][leaks["group"]]
        features = [c for c in data.columns if c not in ("y", "entity")]
        noise = 0.05 * data[features].std().to_numpy()
        copies = data.loc[data.index.repeat(repeats)].reset_index(drop=True)
        copies[features] += rng.normal(size=(len(copies), len(features))) * noise
        data = copies

    if "smote" in leaks and task != "regression":
        features = [c for c in data.columns if c not in ("y", "entity")]
        counts = data["y"].value_counts()
        minority = counts.idxmin()
        n_new = int((counts.max() - counts.min()) * STRENGTH["smote"][leaks["smote"]])
        synthetic = smote(data.loc[data["y"] == minority, features].to_numpy(), n_new, rng)
        extra = pd.DataFrame(synthetic, columns=features)
        extra["y"] = minority
        extra["entity"] = data["entity"].max() + 1 + np.arange(n_new)
        data = pd.concat([data, extra], ignore_index=True)

    if "proxy" in leaks:
        spread = data["y"].std()
        data["proxy"] = data["y"] + rng.normal(size=len(data)) * spread * STRENGTH["proxy"][leaks["proxy"]]

    split = np.where(rng.uniform(size=len(data)) < 0.75, "train", "test")

    if "dup" in leaks:
        train_rows = np.flatnonzero(split == "train")
        n_copy = int(STRENGTH["dup"][leaks["dup"]] * (split == "test").sum())
        copies = data.iloc[rng.choice(train_rows, size=n_copy, replace=False)]
        data = pd.concat([data, copies], ignore_index=True)
        split = np.concatenate([split, ["test"] * n_copy])

    group_col = "entity" if "group" in leaks else None
    if group_col is None:
        data = data.drop(columns=["entity"])
    return data, list(split), group_col, task


def order_spread(game) -> float:
    """Largest change in any player's credit across all orders of adding fixes, relative to the total."""
    n = len(game.players)
    if n < 2 or not game.inflation:
        return 0.0
    credits = {p: [] for p in range(n)}
    for order in itertools.permutations(range(n)):
        mask = 0
        for p in order:
            credits[p].append(game.values[mask | 1 << p] - game.values[mask])
            mask |= 1 << p
    spread = max(max(c) - min(c) for c in credits.values())
    return float(spread / abs(game.inflation))


def run_one(dataset: str, leaks: dict, seed: int, n_boot: int) -> dict:
    data, split, group_col, task = build(dataset, leaks, seed)
    started = time.time()
    audit = Audit.from_files(data, split=split, target="y", group_col=group_col, seed=seed)
    findings = {f.leak_type: f for f in audit.detect()}
    proxy = findings.get("target_proxy")
    flagged = list(proxy.details.get("flagged", [])) if proxy else []
    audit.confirm_proxies([c for c in flagged if c == "proxy"])
    result = audit.quantify(n_boot=n_boot, n_repeats=0)
    game = result.game
    row = {
        "dataset": dataset,
        "task": task,
        "scenario": "+".join(f"{k}:{v}" for k, v in sorted(leaks.items())) or "clean",
        "seed": seed,
        "n_rows": len(data),
        "leaky": result.leaky,
        "corrected": result.corrected,
        "inflation": result.inflation,
        "ci_low": result.inflation_ci[0] if result.inflation_ci else np.nan,
        "ci_high": result.inflation_ci[1] if result.inflation_ci else np.nan,
        "efficiency_gap": abs(sum(game.shapley.values()) - game.inflation),
        "order_spread": order_spread(game),
        "model_fits": game.n_model_calls,
        "seconds": time.time() - started,
    }
    for short, name in LEAK_NAMES.items():
        row[f"planted_{short}"] = leaks.get(short, "")
        row[f"detected_{short}"] = bool(findings.get(name) and findings[name].detected)
        row[f"shapley_{short}"] = game.shapley.get(name, 0.0)
    row["detected_proxy"] = "proxy" in flagged
    row["review_flags"] = len([c for c in flagged if c != "proxy"])
    row["detected_hidden"] = bool(findings.get("hidden_groups") and findings["hidden_groups"].detected)
    for (a, b), value in game.interactions.items():
        row[f"interaction_{a}|{b}"] = value
    return row


PROXY_NOISE = [0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.5]


def proxy_sweep(dataset: str, seeds) -> list[dict]:
    """How often the planted proxy is flagged as its noise grows (detection only, no re-scoring)."""
    rows = []
    for noise in PROXY_NOISE:
        STRENGTH["proxy"]["sweep"] = noise
        for seed in seeds:
            data, split, _, _ = build(dataset, {"proxy": "sweep"}, seed)
            audit = Audit.from_files(data, split=split, target="y", seed=seed)
            finding = {f.leak_type: f for f in audit.detect()}.get("target_proxy")
            flagged = finding.details.get("flagged", []) if finding else []
            score = finding.details.get("scores", {}).get("proxy", np.nan) if finding else np.nan
            rows.append({"dataset": dataset, "noise": noise, "seed": seed,
                         "detected": "proxy" in flagged, "proxy_score": score})
    STRENGTH["proxy"].pop("sweep", None)
    return rows


def scenarios(task: str) -> list[dict]:
    base = [
        {},
        {"dup": "high"}, {"group": "high"}, {"proxy": "high"},
        {"dup": "high", "group": "high"},
        {"dup": "high", "proxy": "low"}, {"dup": "low", "proxy": "high"},
        {"group": "high", "proxy": "high"},
    ]
    if task != "regression":
        base += [{"smote": "high"}, {"dup": "high", "group": "high", "smote": "high"}]
    return base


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--n-boot", type=int, default=200)
    parser.add_argument("--quick", action="store_true", help="one dataset and two seeds, for a smoke test")
    args = parser.parse_args()

    datasets = ["synthetic"] if args.quick else ["breast_cancer", "digits", "diabetes", "synthetic"]
    seeds = range(2 if args.quick else args.seeds)
    rows = []
    for dataset in datasets:
        task = load(dataset)[2]
        for leaks in scenarios(task):
            for seed in seeds:
                rows.append(run_one(dataset, leaks, seed, args.n_boot))
                print(f"{dataset:14s} {rows[-1]['scenario']:40s} seed {seed}  inflation {rows[-1]['inflation']:+.3f}")
    runs = pd.DataFrame(rows)
    sweep = pd.DataFrame([r for dataset in datasets for r in proxy_sweep(dataset, seeds)])
    RESULTS.mkdir(exist_ok=True)
    runs.to_csv(RESULTS / "leakbench_runs.csv", index=False)
    sweep.to_csv(RESULTS / "leakbench_proxy_sweep.csv", index=False)
    summary = summarise(runs, sweep)
    (RESULTS / "leakbench_summary.md").write_text(summary, encoding="utf-8")
    print("\n" + summary)


if __name__ == "__main__":
    main()
