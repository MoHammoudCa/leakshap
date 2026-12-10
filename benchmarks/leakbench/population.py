"""How far a score moves when test rows are removed at random (WP10b plan, W1).

A duplicate filter removes test rows, so the score it leaves is measured on fewer rows. To separate the leak
from the change of test rows, the same number of random test rows that no filter flagged is removed, many
times, from the same predictions, and the change of the score is recorded beside the filter's own change. A
filter whose effect lies far outside that band removes inflation, not just rows. No model is trained again.
"""
from __future__ import annotations

import numpy as np

from leakdeflator.core.evaluate import get_metric

FILTERS = {"dup": "exact_duplicates", "near": "near_duplicates"}
DRAWS = 200
COLUMNS = ("effect", "control", "control_low", "control_high")


def removal_control(game, task: str, seed: int, draws: int = DRAWS) -> dict:
    """For each row filter in the game: its effect and the random-removal band, both as inflation removed.

    Both are measured on the predictions of the full configuration (every fix that is not a row filter), so
    the model is the same and only the removed rows differ.
    """
    out = {f"{name}_{short}": np.nan for short in FILTERS for name in COLUMNS}
    model_fixes = frozenset(p for p, kind in zip(game.players, game.kinds) if kind != "test_filter")
    if model_fixes not in game.configs:
        return out
    preds, removed = game.configs[model_fixes]
    metric = get_metric(game.metric, task)
    flagged = [np.asarray(rows, dtype=int) for rows in removed.values()]
    flagged = np.concatenate(flagged) if flagged else np.array([], dtype=int)
    candidates = np.flatnonzero(~np.isin(preds.rows, flagged))
    base = metric(preds)
    rng = np.random.default_rng(seed)
    for short, name in FILTERS.items():
        rows = removed.get(name)
        if rows is None:
            continue
        drop = np.isin(preds.rows, rows)
        k = int(drop.sum())
        if k == 0:
            continue
        out[f"effect_{short}"] = metric.gain(base, metric(preds.subset(~drop)))
        if k >= len(candidates):
            continue
        gains = []
        for _ in range(draws):
            keep = np.ones(len(preds), dtype=bool)
            keep[rng.choice(candidates, size=k, replace=False)] = False
            gains.append(metric.gain(base, metric(preds.subset(keep))))
        gains = np.asarray(gains, dtype=float)
        gains = gains[np.isfinite(gains)]
        if len(gains):
            out[f"control_{short}"] = float(np.mean(gains))
            out[f"control_low_{short}"] = float(np.quantile(gains, 0.025))
            out[f"control_high_{short}"] = float(np.quantile(gains, 0.975))
    return out
