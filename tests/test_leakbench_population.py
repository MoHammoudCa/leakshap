"""The test rows change between combinations of fixes (Dr. Kadry's review, A1; WP10b plan, W1).

A duplicate filter removes test rows, so part of its effect could come from scoring fewer rows, not from the
leak. LeakBench therefore also removes the same number of random, unflagged test rows and records how far the
score moves; for re-splits it records how much the clean score varies from one leak-free split to the next.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCH))

import leakbench  # noqa: E402
from leakbench import oracle, population  # noqa: E402

from leakdeflator.core.evaluate import PredictionSet  # noqa: E402


class FakeGame:
    """The parts of a GameResult the control reads."""

    def __init__(self, preds, removed, players, kinds, metric="r2"):
        self.players, self.kinds, self.metric = players, kinds, metric
        self.configs = {frozenset(p for p, k in zip(players, kinds) if k != "test_filter"): (preds, removed)}


def regression_preds(n=200, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.normal(size=n)
    return PredictionSet(rows=np.arange(n), y_true=y, values=y + rng.normal(scale=0.5, size=n))


def test_the_control_removes_as_many_random_rows_as_the_filter():
    preds = regression_preds()
    # the "duplicates" are the rows the model predicts perfectly: removing them lowers the score a lot
    copies = np.arange(40)
    preds.values[copies] = preds.y_true[copies]
    game = FakeGame(preds, {"exact_duplicates": copies}, ["exact_duplicates"], ["test_filter"])
    out = population.removal_control(game, "regression", seed=0, draws=100)
    assert out["effect_dup"] > 0                          # removing the copies removes inflation
    assert out["control_low_dup"] <= out["control_dup"] <= out["control_high_dup"]
    assert out["effect_dup"] > out["control_high_dup"]     # far beyond what any random 40 rows do
    assert np.isnan(out["effect_near"])                   # no near-copy filter in this game


def test_the_control_never_draws_rows_a_filter_flagged():
    """The flagged rows are predicted very badly, the others perfectly: drawing a flagged row would raise the
    score, drawing only unflagged rows always lowers it."""
    preds = regression_preds(60)
    preds.values[:] = preds.y_true
    preds.values[:25] = preds.y_true[:25] + 5.0
    removed = {"exact_duplicates": np.arange(10), "near_duplicates": np.arange(10, 25)}
    game = FakeGame(preds, removed, ["exact_duplicates", "near_duplicates"], ["test_filter", "test_filter"])
    out = population.removal_control(game, "regression", seed=0, draws=50)
    assert out["control_low_dup"] > 0 and out["control_low_near"] > 0   # every draw lowered the score
    assert out["effect_dup"] < 0 and out["effect_near"] < 0              # removing the bad rows raised it


def test_no_control_when_too_few_rows_are_left():
    preds = regression_preds(20)
    game = FakeGame(preds, {"exact_duplicates": np.arange(15)}, ["exact_duplicates"], ["test_filter"])
    out = population.removal_control(game, "regression", seed=0, draws=10)
    assert np.isfinite(out["effect_dup"]) and np.isnan(out["control_dup"])


def test_a_leakbench_row_carries_the_control_and_the_truth_spread():
    row = leakbench.run_one("synthetic", {"dup": "high"}, seed=0, n_boot=0)
    for column in ("effect_dup", "control_dup", "control_low_dup", "control_high_dup", "truth_split_sd"):
        assert column in row
    assert np.isfinite(row["effect_dup"]) and np.isfinite(row["control_dup"])
    assert row["control_low_dup"] <= row["control_dup"] <= row["control_high_dup"]
    assert np.isnan(row["truth_split_sd"])                # one split: no spread to report


def test_the_truth_spread_is_the_spread_of_the_leak_free_splits():
    scores = [oracle.twin_score("synthetic", 0, draw=k) for k in range(oracle.TRUTH_SPLITS)]
    assert oracle.truth_spread("synthetic", {"group": "high"}, 0) == pytest.approx(np.std(scores, ddof=1))
    assert np.isnan(oracle.truth_spread("synthetic", {"dup": "high"}, 0))
