import numpy as np
import pandas as pd

from leakdeflator.core.evaluate import get_metric
from leakdeflator.core.sensitivity import preprocessing_sensitivity
from leakdeflator.core.state import AuditState


def test_feature_selection_leakage_shows_up_on_pure_noise():
    """Classic example: many noise features, labels random. Selecting features on all rows
    (including test labels) makes the test score look better than chance."""
    rng = np.random.default_rng(0)
    n, p = 200, 300
    data = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"f{i}" for i in range(p)]).assign(y=rng.integers(0, 2, n))
    state = AuditState(data, "y", np.arange(150), np.arange(150, 200))
    res = preprocessing_sensitivity(state, "binary", get_metric("roc_auc", "binary"), k=10, model="linear",
                                    n_boot=200)
    assert res.selection_active and res.k_selected == 10
    assert abs(res.correct - 0.5) < 0.2
    assert res.delta > 0.1
    assert res.delta_ci[0] <= res.delta <= res.delta_ci[1]


def test_scaling_only_when_few_features():
    rng = np.random.default_rng(1)
    data = pd.DataFrame({"a": rng.normal(size=120), "b": rng.normal(size=120)})
    data["y"] = data["a"] * 2 + rng.normal(size=120)
    state = AuditState(data, "y", np.arange(90), np.arange(90, 120))
    res = preprocessing_sensitivity(state, "regression", get_metric("r2", "regression"), k=20, n_boot=50)
    assert not res.selection_active
    assert abs(res.delta) < 0.05
