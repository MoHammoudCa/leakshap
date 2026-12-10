"""Running one LeakBench scenario: plant, audit, and record what LeakDeflator reports."""
from __future__ import annotations

import itertools
import time
from contextlib import contextmanager
from functools import partial
from unittest.mock import patch

import numpy as np

from leakdeflator import Audit
from leakdeflator.core import audit as audit_module
from leakdeflator.core.detectors import TargetProxyDetector

from .configs import scenario_name
from .datasets import TARGET
from .oracle import true_score, truth_spread
from .population import removal_control
from .plant import STRENGTH, build


DEFAULT_ALONE_MIN = TargetProxyDetector().alone_min

LEAK_NAMES = {"dup": "exact_duplicates", "near": "near_duplicates", "group": "group_leakage",
              "hidden": "hidden_groups", "temporal": "temporal_leakage", "proxy": "target_proxy",
              "smote": "oversampling"}

# The ID, missingness and target-encoding checks. They are kept apart from LEAK_NAMES, which the paper
# run and the tool comparison are built on.
NEW_LEAK_NAMES = {"id": "id_leakage", "missing": "missingness_proxy", "tenc": "target_encoding"}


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


@contextmanager
def proxy_rule(alone_min):
    """The proxy check with another `alone_min` (WP10b, W2: re-auditing under a fold's choice)."""
    if alone_min == DEFAULT_ALONE_MIN:
        yield
        return
    with patch.object(audit_module, "TargetProxyDetector", partial(TargetProxyDetector, alone_min=alone_min)):
        yield


def run_one(dataset: str, leaks: dict, seed: int, n_boot: int, natural: bool = False,
            n_repeats: int = 0, model: str = "boosting", near_ratio: float | None = None,
            alone_min: float | None = DEFAULT_ALONE_MIN) -> dict:
    """One audit. `model` is the reference model for the audit and the truth (WP10b, W3); `near_ratio` and
    `alone_min` replace the two tuned thresholds (WP10b, W2); left out, the tool's own values are used."""
    built = build(dataset, leaks, seed, natural)
    started = time.time()
    audit = Audit.from_files(built.data, split=built.split, target=TARGET, group_col=built.group_col,
                             time_col=built.time_col, seed=seed, task=built.task)
    with proxy_rule(alone_min):
        findings = {f.leak_type: f for f in audit.detect(near_ratio=near_ratio)}
    proxy = findings.get("target_proxy")
    flagged = list(proxy.details.get("flagged", [])) if proxy else []
    # the user of the benchmark knows what was planted: every planted column a check asks about is dropped
    planted = set(built.proxies) | set(built.columns.values())
    audit.confirm_proxies([c for c in audit.flagged_columns() if c in planted])
    result = audit.quantify(n_boot=n_boot, n_repeats=n_repeats, model=model)
    game = result.game
    # the twin never has the natural leak: on the natural variant the truth covers both leaks
    clean, truth_splits = true_score(dataset, leaks, seed, natural=False, model=model)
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
    for short, name in NEW_LEAK_NAMES.items():
        column = built.columns.get(short)
        by_check = {leak: f.details.get("flagged", []) for leak, f in findings.items()}
        row[f"planted_{short}"] = leaks.get(short, "")
        row[f"detected_{short}"] = column in by_check[name]
        row[f"caught_by_{short}"] = next((leak for leak, cols in by_check.items() if column in cols), "")
        row[f"other_flags_{short}"] = len([c for c in by_check[name] if c != column])
        row[f"shapley_{short}"] = game.shapley.get(name, 0.0)
    row.update(planted_row_counts(built, findings))
    # the change of test rows between combinations (WP10b, W1): a random-removal band beside each row filter,
    # and the clean score's spread across the leak-free splits that the truth of a re-split averages
    row.update(removal_control(game, built.task, seed))
    row["truth_split_sd"] = truth_spread(dataset, leaks, seed, model=model)
    row["model"] = model
    row.update(planted_proxy_scores(audit, proxy) if "proxy" in leaks else
               {"proxy_alone": np.nan, "proxy_full": np.nan, "proxy_without": np.nan})
    row["detected_natural"] = [c for c in built.proxies if c != "proxy" and c in flagged] if natural else []
    row["detected_natural"] = ",".join(row["detected_natural"])
    row["review_flags"] = len([c for c in flagged if c not in built.proxies])
    for (a, b), value in game.interactions.items():
        row[f"interaction_{a}|{b}"] = value
    return row


# The checks that flag rows, and where each one lists them in its finding.
ROW_CHECKS = {"dup": "test_rows", "near": "test_rows", "smote": "synthetic_rows"}


def planted_row_counts(built, findings: dict) -> dict:
    """For each row-level leak: rows planted, planted rows its own check found, other rows that check flagged."""
    counts = {}
    for short, key in ROW_CHECKS.items():
        planted = set(built.planted_rows.get(short, []))
        finding = findings.get(LEAK_NAMES[short])
        flagged = set(np.asarray(finding.details.get(key, []), dtype=int).tolist()) if finding else set()
        counts[f"rows_planted_{short}"] = len(planted)
        counts[f"rows_found_{short}"] = len(planted & flagged)
        counts[f"rows_other_{short}"] = len(flagged - planted)
    return counts


def planted_proxy_scores(audit, finding) -> dict:
    """What the planted proxy scores alone, what all features score together, and what they score without it.

    The first two are the proxy check's own numbers. The third is measured the same way (same rows, folds
    and model), so the three can be compared.
    """
    from sklearn.model_selection import cross_val_score

    from leakdeflator.core.detectors import TargetProxyDetector, alone_check
    from leakdeflator.core.evaluate import build_pipeline, prepare_features

    details = finding.details if finding else {}
    scores = {"proxy_alone": details.get("scores", {}).get("proxy", np.nan),
              "proxy_full": details.get("full") if details.get("full") is not None else np.nan,
              "proxy_without": np.nan}
    state = audit.state
    detector = TargetProxyDetector()
    detector.task = audit.task
    check = alone_check(state, detector)
    others = [c for c in state.feature_columns if c != "proxy"]
    if check is not None and others:
        X = prepare_features(state.data[others].iloc[check.rows])
        model = build_pipeline(X, check.task, seed=check.seed)
        scores["proxy_without"] = float(np.mean(cross_val_score(model, X, check.y, groups=check.groups, cv=check.cv,
                                                              scoring=check.scoring)))
    return scores


PROXY_NOISE = [0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.5]
# Detection as each new leak gets weaker: the noise in the record order, the gap between the shares of
# empty cells in the two outcome groups, and the number of rows per encoded category.
NEW_LEAK_LEVELS = {"id": [0.05, 0.2, 0.5, 1.0, 2.0], "missing": [0.9, 0.7, 0.5, 0.3, 0.1], "tenc": [2, 3, 5, 10, 25]}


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


# The planted near copies have noise of 1% of each feature's spread. The sweep goes from half of that to
# ten times as much. The levels were set before any sweep was run.
NEAR_NOISE_LEVELS = [0.005, 0.01, 0.02, 0.03, 0.05, 0.1]


def near_sweep(dataset: str, seeds) -> list[dict]:
    """Planted near copies found and ordinary rows flagged as the copies' noise grows (detection only)."""
    rows = []
    for noise in NEAR_NOISE_LEVELS:
        for seed in seeds:
            built = build(dataset, {"near": "high"}, seed, near_noise=noise)
            audit = Audit.from_files(built.data, split=built.split, target=TARGET, group_col=built.group_col,
                                     time_col=built.time_col, seed=seed, task=built.task)
            finding = {f.leak_type: f for f in audit.detect()}["near_duplicates"]
            planted = set(built.planted_rows["near"])
            flagged = {int(r) for r in finding.details.get("test_rows", [])}
            rows.append({"dataset": dataset, "noise": noise, "seed": seed, "planted": len(planted),
                         "found": len(flagged & planted), "other": len(flagged - planted),
                         "bar": finding.details.get("ratio", np.nan)})
    return rows


def new_leak_sweep(dataset: str, seeds) -> list[dict]:
    """How often each new leak is flagged as it gets weaker (detection only, no re-scoring)."""
    rows = []
    for short, levels in NEW_LEAK_LEVELS.items():
        for level in levels:
            STRENGTH[short]["sweep"] = (0.5 - level / 2, 0.5 + level / 2) if short == "missing" else level
            for seed in seeds:
                built = build(dataset, {short: "sweep"}, seed)
                audit = Audit.from_files(built.data, split=built.split, target=TARGET, group_col=built.group_col,
                                         time_col=built.time_col, seed=seed, task=built.task)
                finding = {f.leak_type: f for f in audit.detect()}[NEW_LEAK_NAMES[short]]
                rows.append({"dataset": dataset, "leak": short, "level": level, "seed": seed,
                             "detected": built.columns[short] in finding.details.get("flagged", [])})
        STRENGTH[short].pop("sweep", None)
    return rows
