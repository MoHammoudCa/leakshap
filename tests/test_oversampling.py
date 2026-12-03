import numpy as np
import pandas as pd
import pytest

from leakdeflator import Audit, OversamplingDetector
from leakdeflator.core.evaluate import fit_predict
from leakdeflator.core.resample import smote_resample
from leakdeflator.core.state import AuditState


def smote(X, n_new, rng, k=5):
    """A plain SMOTE: each new row lies between a real row and one of its k neighbours."""
    from sklearn.neighbors import NearestNeighbors

    neighbours = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)[1][:, 1:]
    base = rng.integers(0, len(X), n_new)
    partner = neighbours[base, rng.integers(0, k, n_new)]
    gap = rng.uniform(size=(n_new, 1))
    return X[base] + gap * (X[partner] - X[base])


def imbalanced(seed=0, oversample=True, n_major=600, n_minor=60, d=5, decimals=None):
    """Two classes; with `oversample`, SMOTE fills the minority class before the split.

    Rows 0..n_major-1 are the majority class, then the real minority rows, then the
    synthetic rows. Returns the state and a boolean mask of the synthetic rows.
    """
    rng = np.random.default_rng(seed)
    major = rng.normal(size=(n_major, d))
    minor = rng.normal(loc=0.8, size=(n_minor, d))
    n_synth = n_major - n_minor if oversample else 0
    if oversample:
        minor = np.vstack([minor, smote(minor, n_synth, rng)])
    X = np.vstack([major, minor])
    if decimals is not None:
        X = np.round(X, decimals)
    data = pd.DataFrame(X, columns=[f"x{i}" for i in range(d)])
    data["y"] = [0] * n_major + [1] * len(minor)
    synthetic = np.zeros(len(data), dtype=bool)
    synthetic[n_major + n_minor:] = True
    order = rng.permutation(len(data))
    cut = int(0.8 * len(data))
    return AuditState(data, "y", order[:cut], order[cut:]), synthetic


def flagged_mask(state, finding):
    mask = np.zeros(len(state.data), dtype=bool)
    mask[np.asarray(finding.details.get("synthetic_rows", []), dtype=int)] = True
    return mask


# --- detection ---------------------------------------------------------------------------

def test_finds_pre_split_smote():
    state, _ = imbalanced()
    finding = OversamplingDetector().detect(state)
    assert finding.detected
    assert finding.details["status"] == "detected"
    assert len(finding.details["leaking_train_rows"]) > 0 and len(finding.details["leaking_test_rows"]) > 0


@pytest.mark.parametrize("seed", [0, 1])
def test_recall_and_precision(seed):
    state, synthetic = imbalanced(seed=seed)
    flagged = flagged_mask(state, OversamplingDetector().detect(state))
    recall = (flagged & synthetic).sum() / synthetic.sum()
    precision = (flagged & synthetic).sum() / max(flagged.sum(), 1)
    assert recall >= 0.95
    assert precision >= 0.99


@pytest.mark.parametrize("decimals", [6, 4, 3])
def test_rounded_files_are_still_detected(decimals):
    state, synthetic = imbalanced(decimals=decimals)
    finding = OversamplingDetector().detect(state)
    assert finding.detected
    flagged = flagged_mask(state, finding)
    assert (flagged & synthetic).sum() / synthetic.sum() >= 0.8
    assert (flagged & synthetic).sum() / max(flagged.sum(), 1) >= 0.98


def test_clean_data_is_not_flagged():
    state, _ = imbalanced(oversample=False)
    assert not OversamplingDetector().detect(state).detected


def test_collinear_data_is_not_flagged():
    rng = np.random.default_rng(1)
    t = rng.uniform(size=400)
    data = pd.DataFrame({"a": t, "b": 2 * t + 1, "y": (rng.uniform(size=400) < 0.2).astype(int)})
    state = AuditState(data, "y", np.arange(300), np.arange(300, 400))
    assert not OversamplingDetector().detect(state).detected


def _state_from(X, y, seed=0):
    data = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
    data["y"] = y
    order = np.random.default_rng(seed).permutation(len(data))
    cut = int(0.75 * len(data))
    return AuditState(data, "y", order[:cut], order[cut:])


@pytest.mark.parametrize("name", ["iris", "wine", "breast_cancer", "digits"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_classic_datasets_raise_no_false_alarm(name, seed):
    from sklearn import datasets

    bunch = getattr(datasets, f"load_{name}")()
    finding = OversamplingDetector().detect(_state_from(bunch.data, bunch.target, seed))
    assert not finding.detected
    assert "training rows were made from test rows" not in finding.message


def test_integer_grid_and_lag_features_raise_no_false_alarm():
    rng = np.random.default_rng(0)
    n = 3000
    age, hours, edu = rng.integers(18, 90, n), rng.integers(1, 99, n), rng.integers(1, 17, n)
    y = (0.03 * age + 0.02 * hours + 0.2 * edu + rng.normal(0, 1, n) > 5.5).astype(int)
    assert not OversamplingDetector().detect(_state_from(np.column_stack([age, hours, edu]), y)).detected
    t = np.arange(n)
    lags = np.column_stack([np.sin(t / 50) + t * 0.001, np.sin((t - 1) / 50) + (t - 1) * 0.001])
    assert not OversamplingDetector().detect(_state_from(lags, (rng.uniform(size=n) < 0.2).astype(int))).detected


def test_oversampling_after_the_split_is_not_a_leak():
    rng = np.random.default_rng(3)
    major = rng.normal(size=(600, 5))
    minor = rng.normal(loc=0.8, size=(60, 5))
    order_major, order_minor = rng.permutation(600), rng.permutation(60)
    train_major, test_major = major[order_major[:480]], major[order_major[480:]]
    train_minor, test_minor = minor[order_minor[:48]], minor[order_minor[48:]]
    train_minor = np.vstack([train_minor, smote(train_minor, 480 - 48, rng)])
    X = np.vstack([train_major, train_minor, test_major, test_minor])
    y = np.array([0] * 480 + [1] * len(train_minor) + [0] * 120 + [1] * 12)
    n_train = 480 + len(train_minor)
    data = pd.DataFrame(X, columns=[f"x{i}" for i in range(5)]).assign(y=y)
    state = AuditState(data, "y", np.arange(n_train), np.arange(n_train, len(data)))
    finding = OversamplingDetector().detect(state)
    assert not finding.detected
    assert "after the split" in finding.message


def test_cannot_assess_with_too_few_numeric_columns():
    rng = np.random.default_rng(2)
    data = pd.DataFrame({"a": rng.normal(size=200), "y": (rng.uniform(size=200) < 0.3).astype(int)})
    finding = OversamplingDetector().detect(AuditState(data, "y", np.arange(150), np.arange(150, 200)))
    assert not finding.detected
    assert finding.details["status"] == "cannot_assess"


def test_regression_is_skipped():
    rng = np.random.default_rng(2)
    data = pd.DataFrame({"a": rng.normal(size=100), "b": rng.normal(size=100), "y": rng.normal(size=100)})
    finding = OversamplingDetector().detect(AuditState(data, "y", np.arange(80), np.arange(80, 100)))
    assert not finding.detected


def test_extrapolation_is_off_by_default():
    assert OversamplingDetector().allow_extrapolation is False


# --- fix and filter ----------------------------------------------------------------------

def test_fix_removes_every_synthetic_row_and_re_oversamples():
    state, _ = imbalanced()
    detector = OversamplingDetector()
    finding = detector.detect(state)
    fixed = detector.fix(state)
    synthetic = np.asarray(finding.details["synthetic_rows"])
    assert not np.isin(synthetic, fixed.train_idx).any()
    assert not np.isin(synthetic, fixed.test_idx).any()
    assert fixed.resample is not None and fixed.resample["method"] == "smote"


def test_filter_drops_synthetic_test_rows_and_test_parents():
    state, _ = imbalanced()
    detector = OversamplingDetector()
    details = detector.detect(state).details
    filtered = detector.filter(state)
    assert np.array_equal(filtered.train_idx, state.train_idx)
    synthetic_test = np.intersect1d(details["synthetic_rows"], state.test_idx)
    assert not np.isin(synthetic_test, filtered.test_idx).any()
    assert not np.isin(details["test_parents_of_training_rows"], filtered.test_idx).any()


def test_smote_resample_reaches_the_target_ratio():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4))
    y = np.array([0] * 270 + [1] * 30)
    X_res, y_res = smote_resample(X, y, {"1": 1.0}, rng)
    assert (y_res == 1).sum() == 270
    assert np.allclose(X_res[: len(X)], X)


def test_fit_predict_uses_re_oversampling():
    state, _ = imbalanced()
    fixed = OversamplingDetector().fix(state)
    ps = fit_predict(fixed, "binary")
    assert len(ps) == len(fixed.test_idx)


def test_audit_reports_both_corrected_scores():
    state, _ = imbalanced()
    split = np.where(np.isin(np.arange(len(state.data)), state.train_idx), "train", "test")
    audit = Audit.from_files(state.data.assign(split=split), split="split", target="y")
    names = {f.leak_type: f for f in audit.detect()}
    assert names["oversampling"].detected
    audit.confirm_proxies([])
    result = audit.quantify(n_boot=100, n_repeats=0)
    assert result.shapley["oversampling"] > 0
    assert result.game.n_model_calls == 2
    extra = result.to_dict()["scores"]
    assert "corrected_without_oversampling" in extra
    assert extra["corrected_without_oversampling"] is not None
    assert "without oversampling" in result.summary()


def test_export_reapplies_oversampling_in_safe_pipeline(tmp_path):
    import json
    import subprocess
    import sys

    state, _ = imbalanced()
    split = np.where(np.isin(np.arange(len(state.data)), state.train_idx), "train", "test")
    state.data.assign(split=split).to_csv(tmp_path / "data.csv", index=False)
    audit = Audit.from_files(tmp_path / "data.csv", split="split", target="y")
    audit.detect()
    audit.confirm_proxies([])
    audit.quantify(n_boot=50, n_repeats=0)
    out = tmp_path / "out"
    audit.export(out)

    report = json.loads((out / "report.json").read_text())
    assert report["oversampling_fix"]["method"] == "smote"
    assert report["oversampling_fix"]["targets"] == {"1": pytest.approx(1.0, abs=0.05)}
    script = (out / "safe_pipeline.py").read_text()
    assert "RESAMPLE = {" in script
    run = subprocess.run([sys.executable, str(out / "safe_pipeline.py")], capture_output=True, text=True,
                         timeout=300)
    assert run.returncode == 0, run.stderr
    assert "after re-applying oversampling to the training rows" in run.stdout
