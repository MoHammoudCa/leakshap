"""Running one LeakBench scenario: plant, audit, and record what LeakDeflator reports."""
from __future__ import annotations

import itertools
import time

import numpy as np

from leakdeflator import Audit

from .configs import scenario_name
from .datasets import TARGET
from .oracle import true_score
from .plant import STRENGTH, build


LEAK_NAMES = {"dup": "exact_duplicates", "near": "near_duplicates", "group": "group_leakage",
              "hidden": "hidden_groups", "temporal": "temporal_leakage", "proxy": "target_proxy",
              "smote": "oversampling"}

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


def covered(low: float, high: float, truth: float):
    """Whether the interval contains the truth (missing when the interval is)."""
    return bool(low <= truth <= high) if np.isfinite(low) and np.isfinite(high) else np.nan


def run_one(dataset: str, leaks: dict, seed: int, n_boot: int, natural: bool = False,
            n_repeats: int = 0) -> dict:
    built = build(dataset, leaks, seed, natural)
    started = time.time()
    audit = Audit.from_files(built.data, split=built.split, target=TARGET, group_col=built.group_col,
                             time_col=built.time_col, seed=seed, task=built.task)
    findings = {f.leak_type: f for f in audit.detect()}
    proxy = findings.get("target_proxy")
    flagged = list(proxy.details.get("flagged", [])) if proxy else []
    audit.confirm_proxies([c for c in flagged if c in built.proxies])
    result = audit.quantify(n_boot=n_boot, n_repeats=n_repeats)
    game = result.game
    # the twin never has the natural leak: on the natural variant the truth covers both leaks
    clean, truth_splits = true_score(dataset, leaks, seed, natural=False)
    truth = result.leaky - clean
    low, high = result.inflation_ci if result.inflation_ci else (np.nan, np.nan)
    single = result.bootstrap.inflation_ci if result.bootstrap is not None else (np.nan, np.nan)
    boot = result.interval
    row = {
        "dataset": dataset,
        "task": built.task,
        "variant": "natural" if natural else "clean",
        "scenario": scenario_name(leaks),
        "seed": seed,
        "n_rows": len(built.data),
        "leaky": result.leaky,
        "corrected": result.corrected,
        "inflation": result.inflation,
        "ci_low": low,
        "ci_high": high,
        "ci_method": boot.methods.get("inflation", boot.method) if boot is not None else "",
        "true_inflation": truth,
        "recovery_error": result.inflation - truth,
        "covered": covered(low, high, truth),
        "covered_single_split": covered(*single, truth),
        "truth_splits": truth_splits,
        "seed_repeats": n_repeats,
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
    row["detected_natural"] = [c for c in built.proxies if c != "proxy" and c in flagged] if natural else []
    row["detected_natural"] = ",".join(row["detected_natural"])
    row["review_flags"] = len([c for c in flagged if c not in built.proxies])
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
            built = build(dataset, {"proxy": "sweep"}, seed)
            audit = Audit.from_files(built.data, split=built.split, target=TARGET, group_col=built.group_col,
                                     time_col=built.time_col, seed=seed, task=built.task)
            finding = {f.leak_type: f for f in audit.detect()}.get("target_proxy")
            flagged = finding.details.get("flagged", []) if finding else []
            score = finding.details.get("scores", {}).get("proxy", np.nan) if finding else np.nan
            rows.append({"dataset": dataset, "noise": noise, "seed": seed,
                         "detected": "proxy" in flagged, "proxy_score": score})
    STRENGTH["proxy"].pop("sweep", None)
    return rows
