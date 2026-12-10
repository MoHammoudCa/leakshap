"""The raw scores the two tuned thresholds act on, recorded once per scenario (WP10b plan, W2 step 1).

WP9 set two thresholds on LeakBench's development seeds: the near-copy bar (0.10 of the usual distance
between neighbouring training rows with six or more numeric features, 0.05 with fewer) and the proxy rule for
numeric targets (`alone_min` 0.50). To choose them again by leaving one dataset out, each audit's raw numbers
are recorded once: every test row's distance to its nearest training row and the usual distance (near
copies), every column's score alone and the full model's score (proxies). Any bar of the grid is then applied
afterwards, exactly as the detectors apply it; `reproduced_*` checks that the shipped values give the
detectors' own decisions.
"""
from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors

from leakdeflator import Audit
from leakdeflator.core.detectors import ExactDuplicateDetector, NearDuplicateDetector, TargetProxyDetector, skill

from .configs import scenario_name
from .datasets import TARGET
from .plant import build

# Fixed before any run (WP10b plan v1, section 2).
NEAR_GRID = (0.025, 0.05, 0.075, 0.10, 0.15, 0.20)
ALONE_GRID = (0.30, 0.40, 0.50, 0.60, 0.70, None)      # None: the rule switched off


def near_distances(state) -> tuple[np.ndarray, np.ndarray, float | None, int]:
    """The test rows, each one's distance to its nearest comparable training row, the usual distance between
    neighbouring training rows, and the number of numeric features: what NearDuplicateDetector compares."""
    det = NearDuplicateDetector()
    numeric, text = det._columns(state)
    test = np.asarray(state.test_idx)
    dist = np.full(len(test), np.inf)
    if not numeric or len(state.train_idx) < 3:
        return test, dist, None, len(numeric)
    Z = det._standardise(state, numeric)
    threshold = det._threshold(state, Z)
    if threshold is None:
        return test, dist, None, len(numeric)
    usual = threshold / det.ratio_for(state)
    blocks = det._blocks(state, text)
    for block in np.unique(blocks[test]):
        train_rows = state.train_idx[blocks[state.train_idx] == block]
        here = blocks[test] == block
        if len(train_rows) == 0:
            continue
        dist[here] = NearestNeighbors(n_neighbors=1).fit(Z[train_rows]).kneighbors(Z[test[here]])[0][:, 0]
    return test, dist, usual, len(numeric)


def near_rows(test, dist, usual, bar: float, exact) -> np.ndarray:
    """The test rows flagged as near copies at `bar`, compared as the detector compares them."""
    if usual is None:
        return np.array([], dtype=int)
    return np.setdiff1d(test[dist <= bar * usual], exact)


def proxy_flagged(details: dict, task: str, alone_min, det: TargetProxyDetector | None = None) -> list[str]:
    """The columns TargetProxyDetector flags from its recorded scores, with `alone_min` in place of its own."""
    det = det or TargetProxyDetector()
    scores, full = details.get("scores", {}), details.get("full")
    threshold = det.r2_threshold if task == "regression" else det.auc_threshold
    strong_model = full is not None and full >= det.min_full
    flagged = []
    for col, score in scores.items():
        alone = task == "regression" and full is not None and alone_min is not None and score >= alone_min
        near_full = (strong_model or alone) and score >= det.relative * full
        dominant = (strong_model or alone) and skill(score, task) >= det.dominance * skill(full, task)
        if score >= threshold or near_full or dominant:
            flagged.append(col)
    return flagged


def label(value) -> str:
    return "off" if value is None else f"{value:g}"


def record(dataset: str, leaks: dict, seed: int, natural: bool = False) -> dict:
    """Detect only (no model is scored), and keep what every grid value would decide."""
    built = build(dataset, leaks, seed, natural)
    audit = Audit.from_files(built.data, split=built.split, target=TARGET, group_col=built.group_col,
                             time_col=built.time_col, seed=seed, task=built.task)
    findings = {f.leak_type: f for f in audit.detect()}
    state = audit.state
    row = {"dataset": dataset, "task": built.task, "variant": "natural" if natural else "clean",
           "scenario": scenario_name(leaks), "seed": seed, "planted_near": "near" in leaks,
           "planted_proxy": "proxy" in leaks}

    test, dist, usual, n_numeric = near_distances(state)
    exact = ExactDuplicateDetector().leaking_rows(state)
    planted = np.asarray(built.planted_rows.get("near", []), dtype=int)
    row["n_numeric"] = n_numeric
    for bar in NEAR_GRID:
        rows = near_rows(test, dist, usual, bar, exact)
        row[f"near_any_{label(bar)}"] = len(rows) > 0
        row[f"near_found_{label(bar)}"] = int(np.isin(planted, rows).sum())
    shipped = state_bar = audit.settings["near_ratio"]
    found = np.asarray(findings["near_duplicates"].details.get("test_rows", []), dtype=int)
    row["near_shipped_bar"] = state_bar
    row["reproduced_near"] = bool(np.array_equal(np.sort(found), near_rows(test, dist, usual, shipped, exact)))

    proxy = findings["target_proxy"]
    for alone_min in ALONE_GRID:
        flagged = proxy_flagged(proxy.details, built.task, alone_min)
        row[f"proxy_found_{label(alone_min)}"] = "proxy" in flagged
        row[f"proxy_review_{label(alone_min)}"] = len([c for c in flagged if c not in built.proxies])
    row["reproduced_proxy"] = (sorted(proxy_flagged(proxy.details, built.task, 0.50))
                               == sorted(proxy.details.get("flagged", [])))
    return row
