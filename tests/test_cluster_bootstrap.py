import numpy as np
import pandas as pd
import pytest

from leakshap import Audit, InputError, get_metric
from leakshap.core.state import AuditState
from leakshap.core.uncertainty import bootstrap_game


def grouped_data(n_people=60, visits=10, person_effect=3.0, seed=0, hidden=False):
    rng = np.random.default_rng(seed)
    person = np.repeat(np.arange(n_people), visits)
    base = np.repeat(rng.normal(size=(n_people, 3)), visits, axis=0)
    data = pd.DataFrame(base + 0.1 * rng.normal(size=base.shape), columns=["a", "b", "c"])
    if hidden:
        data["age"] = np.repeat(rng.integers(30, 90, n_people), visits)
        data["sex"] = np.repeat(rng.integers(0, 2, n_people), visits)
    data["pid"] = person
    data["y"] = np.repeat(rng.normal(size=n_people) * person_effect, visits) + rng.normal(size=len(data))
    order = rng.permutation(len(data))
    cut = int(0.75 * len(data))
    return AuditState(data, "y", np.sort(order[:cut]), np.sort(order[cut:]), group_col="pid")


def width(ci):
    return ci[1] - ci[0]


def test_groups_give_a_wider_interval_when_rows_of_a_group_are_alike():
    audit = Audit(grouped_data())
    audit.detect()
    by_rows = audit.quantify(n_boot=300, n_repeats=0, ci_unit="rows")
    by_groups = audit.quantify(n_boot=300, n_repeats=0, ci_unit="auto")
    assert by_rows.bootstrap.unit == "rows"
    assert by_groups.bootstrap.unit == "pid"
    assert width(by_groups.inflation_ci) > 1.5 * width(by_rows.inflation_ci)


def test_groups_without_a_group_effect_give_about_the_same_width():
    rng = np.random.default_rng(1)
    n = 800
    data = pd.DataFrame(rng.normal(size=(n, 4)), columns=["a", "b", "c", "d"])
    data["y"] = (data["a"] + rng.normal(size=n) > 0).astype(int)
    data["batch"] = rng.integers(0, 200, n)
    test = np.arange(600, n)
    copies = data.iloc[rng.choice(600, 60, replace=False)]
    data = pd.concat([data, copies], ignore_index=True)
    test = np.concatenate([test, np.arange(n, len(data))])
    state = AuditState(data, "y", np.arange(600), test)
    audit = Audit(state)
    audit.detect()
    result = audit.quantify(n_boot=400, n_repeats=0, model="linear")
    game = result.game
    rows = bootstrap_game(game, _metric(result), state, 400)
    groups = bootstrap_game(game, _metric(result), state, 400, units=data["batch"].to_numpy(), unit_name="batch")
    ratio = width(groups.inflation_ci) / width(rows.inflation_ci)
    assert 0.6 < ratio < 1.6


def test_every_round_is_a_complete_paired_game():
    audit = Audit(grouped_data())
    audit.detect()
    result = audit.quantify(n_boot=200, n_repeats=0)
    boot = result.bootstrap
    np.testing.assert_allclose(boot.shapley_samples.sum(axis=1), boot.inflation_samples, atol=1e-9)
    np.testing.assert_allclose(boot.leaky_samples - boot.corrected_samples, boot.inflation_samples, atol=1e-9)


def test_pooled_interval_covers_the_seed_repeats():
    audit = Audit(grouped_data(n_people=80))
    audit.detect()
    result = audit.quantify(n_boot=200, n_repeats=4)
    assert result.pooled is not None and result.pooled.scope == "pooled"
    assert result.pooled.n_boot == 5 * 200
    lo, hi = result.inflation_ci
    inside = np.mean([lo <= value <= hi for value in result.repeats.inflation])
    assert inside >= 0.75
    report = result.to_dict()["bootstrap"]
    assert report["ci_unit"] == "pid" and report["ci_scope"] == "pooled" and report["n_units"] > 0
    assert "test_sample" in report
    assert "pooled over 5 splits" in result.summary()


def test_warning_when_few_groups_are_left():
    audit = Audit(grouped_data(n_people=20))
    audit.detect()
    result = audit.quantify(n_boot=100, n_repeats=0)
    assert any("groups of 'pid'" in w for w in result.warnings)


def test_groups_needed_but_missing():
    state = grouped_data()
    state = AuditState(state.data.drop(columns="pid"), "y", state.train_idx, state.test_idx)
    audit = Audit(state)
    audit.detect()
    with pytest.raises(InputError):
        audit.quantify(n_boot=50, n_repeats=0, ci_unit="groups")


def _metric(result):
    return get_metric(result.metric, result.task)


def test_hidden_id_is_used_when_there_is_no_group_column():
    state = grouped_data(hidden=True)
    state = AuditState(state.data.drop(columns="pid"), "y", state.train_idx, state.test_idx)
    audit = Audit(state)
    audit.detect()
    assert audit.findings["hidden_groups"].detected
    result = audit.quantify(n_boot=100, n_repeats=0)
    assert result.bootstrap.unit in ("age + sex", "sex + age", "age")
