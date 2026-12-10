"""The oracle: the true score of a scenario's clean twin.

The clean twin has the same base rows, the same leak-free split and the same seed as the scenario, and
nothing planted. It is scored with LeakDeflator's own reference model, exactly as the audit scores the
leaky data, so the true inflation of a scenario is its leaky score minus its twin's score: the planted
leak is the only difference between the two. Any leftover leak of the base data is present in both and
cancels in the difference.

LeakDeflator fixes group leaks and hidden groups by drawing a new group split, so its corrected score
comes from a split other than the twin's. With few entities, the score changes a lot from one entity
split to the next (WP4 plan v5). For scenarios with these leaks the true clean score is therefore the
average over TRUTH_SPLITS leak-free splits of the same base rows (the expected clean score), and the
audit is run with seed repeats so that its interval covers split-to-split variation too.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from leakdeflator import Audit
from leakdeflator.core.evaluate import fit_predict, get_metric

from .datasets import TARGET, dataset
from .plant import build

TRUTH_SPLITS = 10
RESPLIT_LEAKS = ("group", "hidden")


def score(built, seed: int, metric: str = "auto", model: str = "boosting") -> float:
    """The reference model's score on a built scenario, computed as the audit computes its leaky score."""
    audit = Audit.from_files(built.data, split=built.split, target=TARGET, group_col=built.group_col,
                             time_col=built.time_col, seed=seed, task=built.task)
    return get_metric(metric, audit.task)(fit_predict(audit.state, audit.task, model))


@lru_cache(maxsize=None)
def twin_score(name: str, seed: int, natural: bool = False, metric: str = "auto", draw: int = 0,
               model: str = "boosting") -> float:
    """The clean score of this dataset, seed and variant on one leak-free split (draw 0 is the twin)."""
    return score(build(name, {}, seed, natural, draw=draw), seed, metric, model)


def resplit(name: str, leaks: dict) -> bool:
    """Whether LeakDeflator fixes this scenario by drawing a new split (time datasets keep their one split)."""
    return dataset(name).kind != "time" and any(leak in leaks for leak in RESPLIT_LEAKS)


def truth_spread(name: str, leaks: dict, seed: int, natural: bool = False, metric: str = "auto",
                 model: str = "boosting") -> float:
    """How much the clean score varies across the leak-free splits the truth averages (NaN for one split).

    LeakDeflator fixes a group leak with a new split, so its corrected score comes from other test rows than
    the leaky score; this spread shows how much of a change a new split alone can bring (WP10b, W1).
    """
    if not resplit(name, leaks):
        return float("nan")
    scores = [twin_score(name, seed, natural, metric, draw, model) for draw in range(TRUTH_SPLITS)]
    return float(np.std(scores, ddof=1))


def true_score(name: str, leaks: dict, seed: int, natural: bool = False, metric: str = "auto",
               model: str = "boosting") -> tuple[float, int]:
    """The true clean score of a scenario and the number of leak-free splits it averages."""
    if not resplit(name, leaks):
        return twin_score(name, seed, natural, metric, 0, model), 1
    scores = [twin_score(name, seed, natural, metric, draw, model) for draw in range(TRUTH_SPLITS)]
    return float(np.mean(scores)), TRUTH_SPLITS
