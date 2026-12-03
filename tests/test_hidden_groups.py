import numpy as np
import pandas as pd
import pytest

from leakdeflator import Audit, HiddenGroupDetector
from leakdeflator.core.state import AuditState


def _repeated_visits(n_people=40, visits=20, seed=0, linked=True):
    rng = np.random.default_rng(seed)
    person = np.repeat(np.arange(n_people), visits)
    age = np.repeat(rng.integers(40, 80, n_people), visits)
    sex = np.repeat(rng.integers(0, 2, n_people), visits)
    base = np.repeat(rng.normal(size=(n_people, 3)), visits, axis=0)
    signal = base + 0.2 * rng.normal(size=base.shape)
    if not linked:
        age, sex = rng.permutation(age), rng.permutation(sex)
    data = pd.DataFrame({"age": age, "sex": sex, "v1": signal[:, 0], "v2": signal[:, 1], "v3": signal[:, 2]})
    person_effect = np.repeat(rng.normal(size=n_people) * 3, visits)
    data["y"] = person_effect + rng.normal(size=len(data))
    order = rng.permutation(len(data))
    return AuditState(data, "y", order[:640], order[640:]), person


def test_finds_age_and_sex_as_hidden_id():
    state, _ = _repeated_visits()
    found = HiddenGroupDetector().search(state)
    assert found["columns"] in (["age", "sex"], ["sex", "age"], ["age"])
    assert found["lift"] > 3
    finding = HiddenGroupDetector().detect(state)
    assert finding.detected and finding.share > 0.9


def test_no_hidden_id_when_columns_are_unrelated():
    state, _ = _repeated_visits(linked=False)
    assert HiddenGroupDetector().search(state) is None
    assert not HiddenGroupDetector().detect(state).detected


def test_hidden_group_fix_keeps_each_person_on_one_side():
    state, person = _repeated_visits()
    fixed = HiddenGroupDetector().fix(state)
    assert set(person[fixed.train_idx]).isdisjoint(set(person[fixed.test_idx]))


def test_hidden_group_filter_and_no_candidates():
    state, _ = _repeated_visits()
    filtered = HiddenGroupDetector().filter(state)
    assert len(filtered.test_idx) < len(state.test_idx)
    numeric_only = AuditState(state.data[["v1", "v2", "y"]], "y", state.train_idx, state.test_idx)
    assert HiddenGroupDetector().search(numeric_only) is None


def test_audit_uses_hidden_groups_only_without_group_column(tmp_path):
    state, person = _repeated_visits()
    data = state.data.assign(split=np.where(np.isin(np.arange(len(state.data)), state.train_idx), "train", "test"))
    audit = Audit.from_files(data, split="split", target="y")
    names = [f.leak_type for f in audit.detect()]
    assert "hidden_groups" in names and "group_leakage" not in names
    result = audit.quantify(n_boot=50, n_repeats=0)
    assert "hidden_groups" in result.shapley
    assert result.shapley["hidden_groups"] > 0

    data["person"] = person
    with_group = Audit.from_files(data, split="split", target="y", group_col="person")
    names = [f.leak_type for f in with_group.detect()]
    assert "group_leakage" in names and "hidden_groups" not in names
