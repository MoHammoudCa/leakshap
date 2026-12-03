import inspect

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from leakdeflator import Audit, InputError, get_metric
from leakdeflator.core.state import AuditState
from leakdeflator.core.uncertainty import bca_interval, bootstrap_game, draw_counts
from leakdeflator.core.uncertainty import test_rows as scored_rows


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


# --- BCa, stratified draws and small-sample warnings (WP2) -------------------------------

def scipy_bca(x, level, n_resamples=2000):
    params = inspect.signature(stats.bootstrap).parameters
    seed = {"rng": 0} if "rng" in params else {"random_state": 0}
    return stats.bootstrap((x,), np.mean, method="BCa", confidence_level=level, n_resamples=n_resamples, **seed)


@pytest.mark.parametrize("level", [0.90, 0.95])
def test_bca_equals_scipy_on_a_mean(level):
    x = np.random.default_rng(3).exponential(size=40)      # skewed, so BCa and percentile differ
    res = scipy_bca(x, level)
    jackknife = np.array([np.delete(x, i).mean() for i in range(len(x))])
    ci, note = bca_interval(res.bootstrap_distribution, x.mean(), jackknife, level)
    assert note is None
    np.testing.assert_allclose(ci, (res.confidence_interval.low, res.confidence_interval.high), rtol=1e-10)
    percentile = np.percentile(res.bootstrap_distribution, [50 * (1 - level), 50 * (1 + level)])
    assert not np.allclose(ci, percentile)


def test_bca_falls_back_to_percentile_when_every_round_is_on_one_side():
    samples = np.linspace(1.0, 2.0, 500)
    ci, note = bca_interval(samples, 0.5, np.array([0.4, 0.5, 0.6]), 0.95)
    assert "percentile" in note
    np.testing.assert_allclose(ci, np.percentile(samples, [2.5, 97.5]))


def test_stratified_draws_keep_each_stratum_size():
    strata = np.array([0] * 5 + [1] * 40 + [2] * 3)       # 2 stands for units holding both classes
    counts = draw_counts(strata, 500, np.random.default_rng(0))
    assert counts.shape == (500, len(strata))
    for s in (0, 1, 2):
        assert (counts[:, strata == s].sum(axis=1) == (strata == s).sum()).all()


def rare_positive_case(n_positive_test=3, n_test=200, seed=0):
    rng = np.random.default_rng(seed)
    n = 600 + n_test
    data = pd.DataFrame(rng.normal(size=(n, 3)), columns=["a", "b", "c"])
    y = np.zeros(n, dtype=int)
    train, test = np.arange(600), np.arange(600, n)
    y[rng.choice(train, 60, replace=False)] = 1
    y[rng.choice(test, n_positive_test, replace=False)] = 1
    data["a"] += 1.5 * y
    data["y"] = y
    return AuditState(data, "y", train, test)


def test_stratified_rounds_keep_both_classes():
    # 3 positives among 200 test rows: about 5% of unstratified rounds would have none (no AUC)
    audit = Audit(rare_positive_case(3))
    audit.detect()
    result = audit.quantify(n_boot=2000, n_repeats=0, model="linear")
    assert result.bootstrap.n_used == result.bootstrap.n_boot


def test_every_stratified_round_is_a_complete_game():
    rng = np.random.default_rng(1)
    n = 800
    data = pd.DataFrame(rng.normal(size=(n, 4)), columns=["a", "b", "c", "d"])
    data["y"] = (data["a"] + rng.normal(size=n) > 0.8).astype(int)
    copies = data.iloc[rng.choice(600, 60, replace=False)]
    data = pd.concat([data, copies], ignore_index=True)
    test = np.concatenate([np.arange(600, n), np.arange(n, len(data))])
    audit = Audit(AuditState(data, "y", np.arange(600), test))
    audit.detect()
    result = audit.quantify(n_boot=300, n_repeats=0, model="linear")
    boot = result.bootstrap
    assert result.game.players and boot.n_used == boot.n_boot
    np.testing.assert_allclose(boot.shapley_samples.sum(axis=1), boot.inflation_samples, atol=1e-9)
    np.testing.assert_allclose(boot.leaky_samples - boot.corrected_samples, boot.inflation_samples, atol=1e-9)


def test_warning_when_few_cases_of_the_smaller_class():
    audit = Audit(rare_positive_case(4))
    audit.detect()
    result = audit.quantify(n_boot=200, n_repeats=0, model="linear")
    assert any("Only 4 test rows" in w and "smaller class" in w for w in result.warnings)


def test_warning_when_few_test_rows_and_no_groups():
    rng = np.random.default_rng(2)
    data = pd.DataFrame(rng.normal(size=(125, 3)), columns=["a", "b", "c"])
    data["y"] = data["a"] * 2 + rng.normal(size=125)
    audit = Audit(AuditState(data, "y", np.arange(100), np.arange(100, 125)))
    audit.detect()
    result = audit.quantify(n_boot=200, n_repeats=0, model="linear")
    assert any("Only 25 test rows" in w and "no group column" in w for w in result.warnings)


def test_interval_method_setting():
    audit = Audit(grouped_data())
    audit.detect()
    bca = audit.quantify(n_boot=500, n_repeats=0)
    assert bca.bootstrap.method == "bca" and bca.bootstrap.notes == []
    assert audit.settings["ci_method"] == "bca"
    pct = audit.quantify(n_boot=500, n_repeats=0, ci_method="percentile")
    assert pct.bootstrap.method == "percentile"
    np.testing.assert_allclose(pct.inflation_ci, np.percentile(pct.bootstrap.inflation_samples, [2.5, 97.5]))
    assert pct.to_dict()["bootstrap"]["ci_method"] == "percentile"
    assert audit.settings["ci_method"] == "percentile"
    with pytest.raises(InputError):
        audit.quantify(n_boot=50, n_repeats=0, ci_method="studentized")


def test_pooled_interval_stays_percentile_and_the_single_split_uses_bca():
    audit = Audit(grouped_data(n_people=80))
    audit.detect()
    result = audit.quantify(n_boot=200, n_repeats=2)
    assert result.pooled.method == "percentile" and result.bootstrap.method == "bca"
    report = result.to_dict()["bootstrap"]
    assert report["ci_method"] == "percentile" and report["test_sample"]["ci_method"] == "bca"
    assert "BCa" in result.summary()


def test_bca_falls_back_with_fewer_than_ten_units():
    audit = Audit(grouped_data(n_people=8))
    audit.detect()
    result = audit.quantify(n_boot=200, n_repeats=0)
    assert result.bootstrap.method == "percentile"
    assert any("fewer than 10" in note for note in result.bootstrap.notes)


def test_bca_counts_the_units_behind_each_number():
    # 24 patients in the leaky test set, but only 6 left in the corrected one
    audit = Audit(grouped_data(n_people=24))
    audit.detect()
    result = audit.quantify(n_boot=300, n_repeats=0)
    boot = result.bootstrap
    rows = scored_rows(result.game)
    corrected_groups = len(np.unique(audit.state.data["pid"].to_numpy()[rows]))
    assert boot.n_units >= 10 and corrected_groups < 10
    assert boot.method == "bca"                       # the leaky score still has enough units
    note = " ".join(boot.notes)
    assert "leaky score" not in note
    for name in ("corrected score", "inflation", "Shapley value of group_leakage"):
        assert name in note
    assert f"{corrected_groups} units" in note
    for ci, samples in ((boot.corrected_ci, boot.corrected_samples), (boot.inflation_ci, boot.inflation_samples),
                        (boot.shapley_ci["group_leakage"], boot.shapley_samples[:, 0])):
        np.testing.assert_allclose(ci, np.percentile(samples, [2.5, 97.5]))
    assert any(f"Only {corrected_groups} groups" in w for w in result.warnings)   # same count as the warning


def test_each_interval_is_labelled_with_its_own_method():
    audit = Audit(grouped_data(n_people=24))
    audit.detect()
    result = audit.quantify(n_boot=300, n_repeats=0)
    boot = result.bootstrap
    assert boot.methods["leaky score"] == "bca"
    assert boot.methods["inflation"] == boot.methods["corrected score"] == "percentile"
    assert "percentile bootstrap" in result.summary()          # the headline is the inflation interval
    assert result.to_dict()["bootstrap"]["ci_methods"]["inflation"] == "percentile"
