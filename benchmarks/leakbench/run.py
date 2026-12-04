"""Running one LeakBench scenario: plant, audit, and record what LeakDeflator reports."""
from __future__ import annotations

import itertools
import time

import numpy as np

from leakdeflator import Audit

from .plant import STRENGTH, build


LEAK_NAMES = {"dup": "exact_duplicates", "group": "group_leakage", "proxy": "target_proxy", "smote": "oversampling"}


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
