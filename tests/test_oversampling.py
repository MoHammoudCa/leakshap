import numpy as np
import pandas as pd

from leakshap import Audit, OversamplingDetector
from leakshap.core.state import AuditState


def smote(X, n_new, rng, k=5):
    from sklearn.neighbors import NearestNeighbors

    neighbours = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)[1][:, 1:]
    base = rng.integers(0, len(X), n_new)
    partner = neighbours[base, rng.integers(0, k, n_new)]
    gap = rng.uniform(size=(n_new, 1))
    return X[base] + gap * (X[partner] - X[base])


def imbalanced(seed=0, oversample=True, n_major=600, n_minor=60, d=5):
    rng = np.random.default_rng(seed)
    major = rng.normal(size=(n_major, d))
    minor = rng.normal(loc=0.8, size=(n_minor, d))
    if oversample:
        minor = np.vstack([minor, smote(minor, n_major - n_minor, rng)])
    X = np.vstack([major, minor])
    data = pd.DataFrame(X, columns=[f"x{i}" for i in range(d)])
    data["y"] = [0] * len(major) + [1] * len(minor)
    order = rng.permutation(len(data))
    cut = int(0.8 * len(data))
    return AuditState(data, "y", order[:cut], order[cut:])


def test_finds_pre_split_smote():
    state = imbalanced()
    finding = OversamplingDetector().detect(state)
    assert finding.detected
    result = finding.details
    assert len(result["synthetic_rows"]) > 400
    assert result["class_shares"]["0"] < 0.01
    assert len(result["leaking_train_rows"]) > 0 and len(result["leaking_test_rows"]) > 0


def test_clean_data_is_not_flagged():
    assert not OversamplingDetector().detect(imbalanced(oversample=False)).detected


def test_collinear_data_is_not_flagged():
    rng = np.random.default_rng(1)
    t = rng.uniform(size=400)
    data = pd.DataFrame({"a": t, "b": 2 * t + 1, "y": (rng.uniform(size=400) < 0.2).astype(int)})
    state = AuditState(data, "y", np.arange(300), np.arange(300, 400))
    assert not OversamplingDetector().detect(state).detected


def test_fix_and_filter():
    state = imbalanced()
    result = OversamplingDetector().scan(state)
    fixed = OversamplingDetector().fix(state)
    assert not np.isin(result["leaking_train_rows"], fixed.train_idx).any()
    assert not np.isin(result["leaking_test_rows"], fixed.test_idx).any()
    filtered = OversamplingDetector().filter(state)
    assert np.array_equal(filtered.train_idx, state.train_idx)
    assert len(filtered.test_idx) == len(state.test_idx) - len(result["leaking_test_rows"])


def test_regression_and_few_columns_are_skipped():
    rng = np.random.default_rng(2)
    data = pd.DataFrame({"a": rng.normal(size=100), "y": rng.normal(size=100)})
    state = AuditState(data, "y", np.arange(80), np.arange(80, 100))
    assert OversamplingDetector().scan(state) is None


def test_audit_attributes_inflation_to_oversampling():
    state = imbalanced()
    split = np.where(np.isin(np.arange(len(state.data)), state.train_idx), "train", "test")
    audit = Audit.from_files(state.data.assign(split=split), split="split", target="y")
    names = {f.leak_type: f for f in audit.detect()}
    assert names["oversampling"].detected
    audit.confirm_proxies([])
    result = audit.quantify(n_boot=100, n_repeats=0)
    assert "oversampling" in result.shapley
    assert result.shapley["oversampling"] > 0
    assert result.game.n_model_calls == 2
