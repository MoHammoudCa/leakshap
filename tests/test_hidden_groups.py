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


def _hourly(people=None, seed=0, time=None):
    """Three weeks of hourly readings: calendar columns plus weather that drifts within each day."""
    rng = np.random.default_rng(seed)
    time = pd.date_range("2012-09-20", periods=504, freq="h") if time is None else time
    day_weather = np.repeat(rng.normal(size=21), 24)
    data = pd.DataFrame({"time": time, "weekday": (time.day_of_week + 1) % 7, "mnth": time.month,
                         "hr": time.hour, "temp": day_weather + 0.05 * rng.normal(size=504),
                         "hum": -day_weather + 0.05 * rng.normal(size=504)})
    if people is not None:
        data["visitor"] = people
    data["y"] = data["temp"] + rng.normal(size=504)
    return AuditState(data, "y", np.arange(378), np.arange(378, 504), time_col="time")


def test_calendar_columns_are_not_a_hidden_id():
    state = _hourly()
    assert {"weekday", "mnth", "hr"} <= HiddenGroupDetector.calendar_columns(state)
    assert HiddenGroupDetector().search(state) is None


def test_calendar_columns_need_a_time_column():
    state = _hourly()
    plain = AuditState(state.data.drop(columns="time"), "y", state.train_idx, state.test_idx)
    assert HiddenGroupDetector.calendar_columns(plain) == set()


def test_a_real_id_in_time_data_is_still_found():
    # 12 people measured together every hour, each with their own level: not decided by the calendar
    rng = np.random.default_rng(1)
    people = np.tile(np.arange(12), 42)
    state = _hourly(people, time=pd.DatetimeIndex(np.repeat(pd.date_range("2012-09-20", periods=42, freq="h"), 12)))
    level = rng.normal(size=12)[people] * 3
    data = state.data.assign(temp=level + 0.1 * rng.normal(size=504), hum=-level + 0.1 * rng.normal(size=504))
    state = AuditState(data, "y", state.train_idx, state.test_idx, time_col="time")
    assert "visitor" not in HiddenGroupDetector.calendar_columns(state)
    assert HiddenGroupDetector().search(state)["columns"][0] == "visitor"


def test_one_visit_per_day_does_not_hide_the_id():
    # each date holds one row, so "constant within a date" decides nothing
    rng = np.random.default_rng(2)
    people = np.repeat(np.arange(25), 20)
    data = pd.DataFrame({"time": pd.date_range("2010-01-01", periods=500, freq="D") + pd.Timedelta(hours=9),
                         "visitor": people, "x": rng.normal(size=25)[people] + 0.1 * rng.normal(size=500)})
    data["y"] = data["x"] + rng.normal(size=500)
    order = rng.permutation(500)
    state = AuditState(data, "y", order[:375], order[375:], time_col="time")
    assert "visitor" not in HiddenGroupDetector.calendar_columns(state)


def test_a_few_copied_records_do_not_turn_the_calendar_into_an_id():
    # 5% of the rows are records copied to other times: their weekday no longer matches their date
    state = _hourly()
    rng = np.random.default_rng(4)
    copies = state.data.iloc[rng.choice(378, 25, replace=False)].copy()
    copies["time"] = state.data["time"].iloc[rng.choice(np.arange(378, 504), 25)].to_numpy()
    data = pd.concat([state.data, copies], ignore_index=True)
    test = np.concatenate([state.test_idx, np.arange(504, 529)])
    state = AuditState(data, "y", state.train_idx, test, time_col="time")
    assert {"weekday", "hr"} <= HiddenGroupDetector.calendar_columns(state)
