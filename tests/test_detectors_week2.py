import numpy as np
import pandas as pd
import pytest

from leakdeflator.core.detectors import (
    ExactDuplicateDetector,
    GroupLeakageDetector,
    NearDuplicateDetector,
    TargetProxyDetector,
    TemporalLeakageDetector,
)
from leakdeflator.core.errors import InputError
from leakdeflator.core.state import AuditState
from leakdeflator import Audit


def test_exact_duplicates_ignore_case_and_spaces():
    data = pd.DataFrame({"name": ["Ann", "bob", " ann ", "BOB"], "x": [1.0, 2.0, 1.0, 2.0], "y": [0, 1, 0, 1]})
    state = AuditState(data, "y", np.array([0, 1]), np.array([2, 3]))
    assert ExactDuplicateDetector().detect(state).n_affected == 2
    assert ExactDuplicateDetector(normalise=False).detect(state).n_affected == 0


def test_near_duplicates_respect_categorical_blocks():
    rng = np.random.default_rng(0)
    data = pd.DataFrame({"a": rng.normal(size=100), "b": rng.normal(size=100),
                         "site": rng.choice(["x", "y"], 100), "y": 0})
    copy = data.iloc[:4].copy()
    copy["a"] += 1e-4
    same_site = copy.copy()
    other_site = copy.copy()
    other_site["site"] = other_site["site"].map({"x": "y", "y": "x"})
    full = pd.concat([data, same_site, other_site], ignore_index=True)
    state = AuditState(full, "y", np.arange(100), np.arange(100, 108))
    leaking = NearDuplicateDetector().leaking_rows(state)
    assert set(leaking) == set(range(100, 104))


def _grouped_classification(seed=2):
    rng = np.random.default_rng(seed)
    patients = np.repeat(np.arange(40), 5)
    label = np.repeat(rng.integers(0, 2, 40), 5)
    data = pd.DataFrame({"pid": patients, "x": rng.normal(size=200), "y": label})
    order = rng.permutation(200)
    return AuditState(data, "y", order[:150], order[150:], group_col="pid")


def test_group_fix_classification_is_stratified_and_disjoint():
    state = _grouped_classification()
    fixed = GroupLeakageDetector().fix(state)
    assert set(fixed.train["pid"]).isdisjoint(set(fixed.test["pid"]))
    assert fixed.test["y"].nunique() == 2


def test_group_filter_drops_shared_test_rows_only():
    state = _grouped_classification()
    filtered = GroupLeakageDetector().filter(state)
    assert np.array_equal(filtered.train_idx, state.train_idx)
    assert len(filtered.test_idx) < len(state.test_idx)
    assert set(filtered.test["pid"]).isdisjoint(set(state.train["pid"]))


def _timed_state(shuffle=True, seed=3):
    rng = np.random.default_rng(seed)
    data = pd.DataFrame({"when": pd.date_range("2025-01-01", periods=100, freq="D"),
                         "x": rng.normal(size=100), "y": rng.normal(size=100)})
    order = rng.permutation(100) if shuffle else np.arange(100)
    return AuditState(data, "y", order[:80], order[80:], time_col="when")


def test_temporal_detects_random_split():
    finding = TemporalLeakageDetector().detect(_timed_state())
    assert finding.detected and finding.share > 0.5


def test_temporal_clean_when_split_by_time():
    assert not TemporalLeakageDetector().detect(_timed_state(shuffle=False)).detected


def test_temporal_fix_puts_all_test_after_train():
    fixed = TemporalLeakageDetector().fix(_timed_state())
    assert fixed.train["when"].max() < fixed.test["when"].min()
    assert len(fixed.test_idx) == 20
    assert not TemporalLeakageDetector().detect(fixed).detected


def test_temporal_fix_with_gap_and_numeric_time():
    data = pd.DataFrame({"t": np.arange(100), "x": np.arange(100.0), "y": np.arange(100.0)})
    state = AuditState(data, "y", np.arange(0, 100, 2), np.arange(1, 100, 2), time_col="t")
    fixed = TemporalLeakageDetector(gap=5).fix(state)
    assert fixed.test["t"].min() - fixed.train["t"].max() > 5


def test_temporal_filter_keeps_only_late_test_rows():
    rng = np.random.default_rng(8)
    early = rng.permutation(85)
    state = _timed_state()
    state = state.with_split(early[:70], np.concatenate([early[70:], np.arange(85, 100)]))
    filtered = TemporalLeakageDetector().filter(state)
    assert len(filtered.test_idx) == 15
    assert filtered.test["when"].min() >= state.train["when"].max()


def test_temporal_errors():
    data = pd.DataFrame({"t": ["not a date", "x", "y", "z"], "y": [1.0, 2.0, 3.0, 4.0]})
    state = AuditState(data, "y", np.array([0, 1]), np.array([2, 3]), time_col="t")
    with pytest.raises(InputError, match="could not be read"):
        TemporalLeakageDetector().detect(state)
    same = AuditState(pd.DataFrame({"t": [1, 1, 1, 1], "y": [1.0, 2.0, 3.0, 4.0]}), "y",
                      np.array([0, 1]), np.array([2, 3]), time_col="t")
    with pytest.raises(InputError, match="same timestamp"):
        TemporalLeakageDetector().fix(same)


def test_temporal_skipped_without_column(clean_state):
    assert "Skipped" in TemporalLeakageDetector().detect(clean_state).message


def _proxy_state():
    rng = np.random.default_rng(4)
    n = 400
    x = rng.normal(size=n)
    y = (x + rng.normal(size=n) > 0).astype(int)
    data = pd.DataFrame({
        "x": x,
        "noise": rng.normal(size=n),
        "outcome_code": np.where(y == 1, "closed_won", "closed_lost"),
        "y": y,
    })
    return AuditState(data, "y", np.arange(300), np.arange(300, 400))


def test_target_proxy_flags_coded_label():
    finding = TargetProxyDetector().detect(_proxy_state())
    assert finding.detected
    assert finding.details["flagged"] == ["outcome_code"]
    assert finding.details["scores"]["outcome_code"] > 0.99


def test_target_proxy_fix_uses_confirmed_columns():
    state = _proxy_state()
    fixed = TargetProxyDetector(confirmed=["outcome_code"]).fix(state)
    assert "outcome_code" not in fixed.data.columns
    assert TargetProxyDetector(confirmed=[]).fix(state) is state


def test_target_proxy_quiet_on_clean_regression(clean_state):
    data = clean_state.data.assign(y=clean_state.data["x1"] + np.random.default_rng(5).normal(size=120))
    state = AuditState(data, "y", clean_state.train_idx, clean_state.test_idx)
    finding = TargetProxyDetector(check_full_model=False).detect(state)
    assert not finding.detected


def test_target_proxy_cannot_filter():
    with pytest.raises(NotImplementedError):
        TargetProxyDetector().filter(_proxy_state())


def test_filter_may_empty_the_test_set():
    data = pd.DataFrame({"pid": [1, 1, 2, 2], "x": [1.0, 2.0, 3.0, 4.0], "y": [0, 1, 0, 1]})
    state = AuditState(data, "y", np.array([0, 2]), np.array([1, 3]), group_col="pid")
    filtered = GroupLeakageDetector().filter(state)
    assert len(filtered.test_idx) == 0 and filtered.test_fraction == 0


def test_target_proxy_check_survives_a_class_with_one_row():
    """A multiclass target where one class has a single training row: no cross-validation is possible,
    so the check reports nothing instead of crashing (found by LeakBench on Abalone's ring counts)."""
    rng = np.random.default_rng(0)
    y = np.r_[np.repeat([1, 2, 3], 30), 4]
    data = pd.DataFrame({"x": rng.normal(size=len(y)), "y": y})
    state = AuditState(data, "y", np.arange(len(y)), np.array([], dtype=int), allow_empty_test=True)
    finding = TargetProxyDetector().detect(state)
    assert not finding.detected


def test_proxy_check_uses_the_audit_task_for_a_whole_number_target():
    # ages in years: whole numbers with a one-row class, but the audit says regression
    rng = np.random.default_rng(3)
    years = rng.integers(1, 11, 400)
    years[0] = 15
    data = pd.DataFrame({"x": rng.normal(size=400), "proxy": years + 0.1 * rng.normal(size=400), "y": years})
    split = ["train"] * 300 + ["test"] * 100
    audit = Audit.from_files(data, split=split, target="y", task="regression", seed=0)
    finding = {f.leak_type: f for f in audit.detect()}["target_proxy"]
    assert finding.details["metric"] == "r2"
    assert finding.detected and "proxy" in finding.details["flagged"]
