import numpy as np
import pandas as pd
import pytest

from leakshap import AuditState, Finding


def make_data(n: int = 10) -> pd.DataFrame:
    return pd.DataFrame({"a": range(n), "g": [i // 2 for i in range(n)], "t": range(n), "y": [0, 1] * (n // 2)})


def test_feature_columns_exclude_roles():
    state = AuditState(make_data(), "y", np.arange(6), np.arange(6, 10), group_col="g", time_col="t")
    assert state.feature_columns == ["a"]


def test_train_test_views_and_fraction():
    state = AuditState(make_data(), "y", np.arange(6), np.arange(6, 10))
    assert len(state.train) == 6 and len(state.test) == 4
    assert state.test_fraction == pytest.approx(0.4)


def test_from_split_labels_ignores_other_labels():
    labels = ["train"] * 5 + ["Test"] * 3 + ["validation"] * 2
    state = AuditState.from_split_labels(make_data(), "y", labels)
    assert list(state.train_idx) == [0, 1, 2, 3, 4]
    assert list(state.test_idx) == [5, 6, 7]


def test_from_split_labels_length_mismatch():
    with pytest.raises(ValueError, match="one entry per data row"):
        AuditState.from_split_labels(make_data(), "y", ["train", "test"])


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"target": "missing"}, "Target column"),
        ({"group_col": "missing"}, "not in the data"),
        ({"train_idx": np.array([], dtype=int)}, "must contain rows"),
        ({"test_idx": np.array([5, 99])}, "outside the data"),
        ({"train_idx": np.array([0, 0, 1])}, "repeated rows"),
        ({"test_idx": np.array([5, 6])}, "both the training and the test set"),
    ],
)
def test_validation_errors(kwargs, message):
    args = {"data": make_data(), "target": "y", "train_idx": np.arange(6), "test_idx": np.arange(6, 10)}
    args.update(kwargs)
    with pytest.raises(ValueError, match=message):
        AuditState(**args)


def test_with_split_returns_copy_and_clears_findings():
    state = AuditState(make_data(), "y", np.arange(6), np.arange(6, 10))
    state.findings["x"] = Finding("x", True, 1, 0.25, "m")
    new = state.with_split(np.arange(8), np.arange(8, 10))
    assert len(new.test_idx) == 2 and new.findings == {}
    assert len(state.test_idx) == 4  # original untouched


def test_without_features():
    state = AuditState(make_data(), "y", np.arange(6), np.arange(6, 10), group_col="g")
    assert "a" not in state.without_features(["a"]).data.columns
    with pytest.raises(ValueError, match="protected"):
        state.without_features(["g"])


def test_rng_is_reproducible():
    state = AuditState(make_data(), "y", np.arange(6), np.arange(6, 10), seed=7)
    assert state.rng().random() == state.rng().random()
    assert state.rng(1).random() != state.rng(2).random()


def test_finding_to_dict_converts_arrays():
    finding = Finding("dup", True, 2, 0.5, "msg", {"rows": np.array([1, 2])})
    assert finding.to_dict()["details"]["rows"] == [1, 2]
