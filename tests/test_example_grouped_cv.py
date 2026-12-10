"""Grouped cross-validation of the Parkinson's example (WP10b, W4), on generated grouped data."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "parkinsons" / "grouped_cv.py"
spec = importlib.util.spec_from_file_location("grouped_cv", SCRIPT)
grouped_cv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grouped_cv)


def grouped_data(n_groups=20, per=15, seed=0):
    """Each group has its own level of the target; one feature is the group's level (a group leak)."""
    rng = np.random.default_rng(seed)
    level = rng.normal(scale=3, size=n_groups)
    rows = []
    for g in range(n_groups):
        for _ in range(per):
            x = rng.normal()
            rows.append({"g": g, "x": x, "level": level[g], "y": 2 * x + level[g] + rng.normal(scale=0.5)})
    return pd.DataFrame(rows)


def test_every_row_is_predicted_by_a_model_that_never_saw_its_group():
    frame = grouped_data()
    out = grouped_cv.grouped_cv(frame, ["x"], "y", "g", folds=5, n_boot=50)
    assert out["n_groups"] == 20
    assert out["r2_ci"][0] <= out["r2"] <= out["r2_ci"][1]
    assert out["rmse"] > 2                                   # the group levels cannot be learned for new groups


def test_a_group_level_feature_is_not_a_leak_across_groups_but_helps_within():
    frame = grouped_data()
    with_level = grouped_cv.grouped_cv(frame, ["x", "level"], "y", "g", folds=5, n_boot=20)
    assert with_level["rmse"] < 2                            # the level is known for a new group: it helps
