"""The review tables (WP10b) are computed from results files; checked here on small made-up tables."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCH))

import review_assets  # noqa: E402


def runs(n=6, shift=0.0):
    rows = []
    for i in range(n):
        planted = "high" if i < 4 else ""
        rows.append({"dataset": "d", "variant": "clean", "scenario": "dup:high" if planted else "clean", "seed": i,
                     "planted_dup": planted, "detected_dup": bool(planted) and i != 3, "covered": i != 2,
                     "recovery_error": 0.01 * i, "inflation": 0.05, "true_inflation": 0.05 + 0.01 * i + shift * i * i,
                     "effect_dup": 0.05 if planted else np.nan, "control_dup": 0.0, "control_low_dup": -0.01,
                     "control_high_dup": 0.01 if planted else np.nan, "truth_split_sd": np.nan})
    return pd.DataFrame(rows)


def test_the_population_table_counts_effects_beyond_the_random_band():
    text = "\n".join(review_assets.population_table(runs()))
    assert "| Exact duplicates | 4 | +0.050 | +0.010 | 100% |" in text


def test_coverage_is_counted_as_the_leakbench_summary_counts_it():
    n, err, found, every = review_assets.coverage(runs())
    assert n == 4 and found == 2 / 3 and every == 3 / 4


def test_the_models_table_compares_the_two_truths():
    text = "\n".join(review_assets.models_table(runs(), runs(shift=0.01)))
    assert "Gradient boosting" in text and "Linear" in text and "Spearman correlation" in text


def test_the_lodo_line_counts_folds_that_kept_the_shipped_values():
    folds = pd.DataFrame({"near_bar": [0.1, 0.1, 0.15], "shipped_bar": [0.1, 0.1, 0.1],
                          "alone_min": ["0.5", "0.6", "n/a (classification)"]})
    text = " ".join(review_assets.lodo_table(folds, {"near_many": 0.1, "alone_min": "0.5"}))
    assert "bar in 2 of 10 folds" in text and "(alone_min 0.5) in 1 of 2 folds" in text
