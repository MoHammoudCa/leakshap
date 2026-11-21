import numpy as np
import pandas as pd
import pytest

from leakshap import (
    AuditState,
    ExactDuplicateDetector,
    GroupLeakageDetector,
    NearDuplicateDetector,
    suggest_group_columns,
)


def plant_rows(state: AuditState, rows: pd.DataFrame) -> AuditState:
    """Append rows to the data and put them in the test set."""
    data = pd.concat([state.data, rows], ignore_index=True)
    new_idx = np.arange(len(state.data), len(data))
    return AuditState(data, state.target, state.train_idx, np.concatenate([state.test_idx, new_idx]), seed=state.seed)


# ---------- exact duplicates ----------

def test_exact_duplicates_none_in_clean_data(clean_state):
    finding = ExactDuplicateDetector().detect(clean_state)
    assert not finding.detected and finding.n_affected == 0


def test_exact_duplicates_found_and_fixed(clean_state):
    copies = clean_state.train.iloc[:5].copy()
    state = plant_rows(clean_state, copies)
    finding = ExactDuplicateDetector().detect(state)
    assert finding.detected and finding.n_affected == 5
    assert finding.share == pytest.approx(5 / 35)

    fixed = ExactDuplicateDetector().fix(state)
    assert len(fixed.test_idx) == 30
    assert not ExactDuplicateDetector().detect(fixed).detected


def test_exact_duplicates_ignore_the_label(clean_state):
    copies = clean_state.train.iloc[:3].copy()
    copies["y"] = 1 - copies["y"]  # same features, flipped label: still a leak
    state = plant_rows(clean_state, copies)
    assert ExactDuplicateDetector().detect(state).n_affected == 3


# ---------- near duplicates ----------

def test_near_duplicates_none_in_clean_data(clean_state):
    assert not NearDuplicateDetector().detect(clean_state).detected


def test_near_duplicates_found_and_fixed(clean_state):
    near = clean_state.train.iloc[:6].copy()
    near["x1"] += 1e-4
    state = plant_rows(clean_state, near)
    finding = NearDuplicateDetector().detect(state)
    assert finding.detected and finding.n_affected == 6
    assert finding.details["threshold"] > 0

    fixed = NearDuplicateDetector().fix(state)
    assert len(fixed.test_idx) == 30


def test_near_duplicates_do_not_count_exact_copies(clean_state):
    state = plant_rows(clean_state, clean_state.train.iloc[:4].copy())
    assert NearDuplicateDetector().detect(state).n_affected == 0


def test_near_duplicates_skip_without_numeric_columns():
    data = pd.DataFrame({"c": list("abcdefgh"), "y": [0, 1] * 4})
    state = AuditState(data, "y", np.arange(6), np.arange(6, 8))
    finding = NearDuplicateDetector().detect(state)
    assert not finding.detected and "Skipped" in finding.message


def test_near_duplicates_false_positive_rate_is_low():
    rng = np.random.default_rng(5)
    data = pd.DataFrame({"a": rng.normal(size=2000), "b": rng.normal(size=2000), "c": rng.normal(size=2000), "y": 0})
    state = AuditState(data, "y", np.arange(1500), np.arange(1500, 2000))
    assert NearDuplicateDetector().detect(state).share < 0.01


def test_near_duplicates_rejects_bad_ratio():
    with pytest.raises(ValueError):
        NearDuplicateDetector(ratio=1.5)


# ---------- group leakage ----------

def test_group_leakage_found_in_random_split(grouped_data):
    rng = np.random.default_rng(3)
    order = rng.permutation(len(grouped_data))
    state = AuditState(grouped_data, "y", order[:150], order[150:], group_col="patient_id")
    finding = GroupLeakageDetector().detect(state)
    assert finding.detected
    assert finding.n_affected > 0 and len(finding.details["shared_groups"]) > 0


def test_group_leakage_fix_separates_groups(grouped_data):
    rng = np.random.default_rng(3)
    order = rng.permutation(len(grouped_data))
    state = AuditState(grouped_data, "y", order[:150], order[150:], group_col="patient_id", seed=11)
    fixed = GroupLeakageDetector().fix(state)

    train_groups = set(fixed.train["patient_id"])
    test_groups = set(fixed.test["patient_id"])
    assert train_groups.isdisjoint(test_groups)
    assert len(fixed.train_idx) + len(fixed.test_idx) == 200
    assert fixed.test_fraction == pytest.approx(0.25, abs=0.06)
    assert not GroupLeakageDetector().detect(fixed).detected


def test_group_leakage_fix_is_reproducible(grouped_data):
    order = np.random.default_rng(3).permutation(len(grouped_data))
    state = AuditState(grouped_data, "y", order[:150], order[150:], group_col="patient_id", seed=11)
    first = GroupLeakageDetector().fix(state)
    second = GroupLeakageDetector().fix(state)
    assert np.array_equal(first.test_idx, second.test_idx)


def test_group_leakage_none_when_split_by_group(grouped_data):
    state = AuditState(grouped_data, "y", np.arange(150), np.arange(150, 200), group_col="patient_id")
    assert not GroupLeakageDetector().detect(state).detected


def test_group_leakage_without_column(clean_state):
    detector = GroupLeakageDetector()
    assert "Skipped" in detector.detect(clean_state).message
    assert detector.fix(clean_state) is clean_state


def test_group_column_given_to_detector_overrides_state(grouped_data):
    order = np.random.default_rng(3).permutation(len(grouped_data))
    state = AuditState(grouped_data, "y", order[:150], order[150:])
    assert GroupLeakageDetector("patient_id").detect(state).detected


def test_suggest_group_columns(grouped_data):
    suggestions = suggest_group_columns(grouped_data, target="y")
    assert suggestions[0] == "patient_id"
    assert "signal" not in suggestions  # float columns are never suggested
