"""How close a test row must be to a training row to count as a near copy.

The bar is a share of the usual distance between neighbouring training rows.

- At 0.05 the check found 10% of the copies LeakBench plants in Abalone and 17% in Bike (noise of 1% of each
  feature's spread): in data with few features that noise is a larger share of the usual distance. At 0.10 it
  finds 83% and 97% and flags no clean dataset that was unflagged before. From 0.11 on, naturally close rows in
  the wine data are flagged.
- With few features, ordinary rows fall under the bar by chance. In simulations with nothing planted, a bar of
  0.10 flags a clean dataset in up to 38% of cases with three features, 6% with four, 1% with five and none
  with six or more. So 0.10 is used from six numeric features on, and 0.05 below that.
"""
import numpy as np
import pandas as pd
import pytest

from leakdeflator import Audit, AuditState, NearDuplicateDetector


def with_copies_at(share: float, features=6, n=400, n_copies=30, seed=0) -> tuple[AuditState, np.ndarray]:
    """Training rows copied into the test set, each moved by `share` of the usual distance between neighbours."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(rng.normal(size=(n, features)), columns=[f"f{i}" for i in range(features)])
    frame["y"] = (frame["f0"] > 0).astype(int)
    train, test = np.arange(300), np.arange(300, n)
    values = frame.drop(columns="y").to_numpy()
    mean, spread = values[train].mean(axis=0), values[train].std(axis=0)
    z = (values[train] - mean) / spread
    gaps = np.sort(np.linalg.norm(z[:, None, :] - z[None, :, :], axis=2), axis=1)[:, 1]
    usual = float(np.median(gaps))
    source = rng.choice(train, size=n_copies, replace=False)
    direction = rng.normal(size=(n_copies, features))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    copies = frame.iloc[source].copy()
    copies[frame.columns[:features]] = values[source] + direction * share * usual * spread
    data = pd.concat([frame, copies], ignore_index=True)
    planted = np.arange(n, n + n_copies)
    return AuditState(data, "y", train, np.concatenate([test, planted])), planted


def test_with_six_features_the_bar_is_a_tenth():
    state, planted = with_copies_at(0.08)
    finding = NearDuplicateDetector().detect(state)
    assert finding.details["ratio"] == 0.10
    assert set(finding.details["test_rows"]) == set(planted)


def test_the_old_bar_missed_them():
    state, _ = with_copies_at(0.08)
    assert len(NearDuplicateDetector(ratio=0.05).leaking_rows(state)) == 0


def test_rows_further_than_a_tenth_are_left_alone():
    state, _ = with_copies_at(0.13)
    assert len(NearDuplicateDetector().leaking_rows(state)) == 0


@pytest.mark.parametrize("features", [1, 3, 5])
def test_with_fewer_features_the_bar_stays_at_a_twentieth(features):
    state, _ = with_copies_at(0.03, features=features)
    assert NearDuplicateDetector().detect(state).details["ratio"] == 0.05


def test_a_bar_given_by_hand_is_used_whatever_the_data():
    few, _ = with_copies_at(0.08, features=3)
    assert NearDuplicateDetector(ratio=0.2).detect(few).details["ratio"] == 0.2
    many, planted = with_copies_at(0.08)
    assert NearDuplicateDetector(ratio=0.05).detect(many).details["ratio"] == 0.05


def test_a_finding_on_one_or_two_features_says_the_check_is_weak_there():
    state, _ = with_copies_at(0.03, features=2)
    finding = NearDuplicateDetector().detect(state)
    assert finding.detected and "by chance" in finding.message and finding.details["few_features"]
    many, _ = with_copies_at(0.08)
    finding = NearDuplicateDetector().detect(many)
    assert "by chance" not in finding.message and not finding.details["few_features"]


def test_an_audit_records_the_bar_it_used():
    state, planted = with_copies_at(0.08)
    split = np.where(np.isin(np.arange(len(state.data)), state.train_idx), "train", "test")
    audit = Audit.from_files(state.data, split=list(split), target="y")
    found = {f.leak_type: f for f in audit.detect()}["near_duplicates"]
    assert found.detected and found.n_affected == len(planted) and audit.settings["near_ratio"] == 0.10
    strict = Audit.from_files(state.data, split=list(split), target="y")
    assert not {f.leak_type: f for f in strict.detect(near_ratio=0.05)}["near_duplicates"].detected
    assert strict.settings["near_ratio"] == 0.05

    few, _ = with_copies_at(0.03, features=2)
    split = np.where(np.isin(np.arange(len(few.data)), few.train_idx), "train", "test")
    audit = Audit.from_files(few.data, split=list(split), target="y")
    audit.detect()
    assert audit.settings["near_ratio"] == 0.05       # what reproduce.py will pass, so the audit can be repeated


def test_an_audit_saved_before_the_change_is_reproduced_with_its_own_bar():
    """A saved audit without the setting was run at 0.05, so its reproduce script must say 0.05."""
    import inspect

    from leakdeflator.io import repro

    assert 'settings.get("near_ratio", 0.05)' in inspect.getsource(repro)


@pytest.mark.parametrize("ratio", [0.0, 1.0])
def test_the_bar_must_be_a_share(ratio):
    with pytest.raises(ValueError):
        NearDuplicateDetector(ratio=ratio)


def test_the_bar_does_not_move_when_a_later_step_drops_a_column():
    """Removing a proxy column leaves five features; the near-copy fix must still remove the rows it reported."""
    state, planted = with_copies_at(0.08)
    split = np.where(np.isin(np.arange(len(state.data)), state.train_idx), "train", "test")
    audit = Audit.from_files(state.data, split=list(split), target="y")
    audit.detect()
    detector = audit.detectors["near_duplicates"]
    fewer = AuditState(state.data.drop(columns="f5"), "y", state.train_idx, state.test_idx)
    assert detector.ratio_for(fewer) == 0.10
    assert NearDuplicateDetector().ratio_for(fewer) == 0.05
