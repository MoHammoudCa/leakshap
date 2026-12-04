import threading

import numpy as np
import pandas as pd
import pytest

from leakdeflator import (
    AuditCancelled,
    AuditState,
    ExactDuplicateDetector,
    GroupLeakageDetector,
    NearDuplicateDetector,
    PredictionSet,
    TargetProxyDetector,
    TemporalLeakageDetector,
    fit_predict,
    get_metric,
    make_players,
    run_game,
    shapley_values,
)
from leakdeflator.core.game import interaction_values


def _values(n, fn):
    return np.array([fn({k for k in range(n) if m >> k & 1}) for m in range(1 << n)])


def test_shapley_additive_game_returns_the_weights():
    weights = [0.3, -0.1, 0.05]
    v = _values(3, lambda S: sum(weights[k] for k in S))
    assert np.allclose(shapley_values(v, 3), weights)
    assert np.allclose(interaction_values(v, 3), 0)


def test_shapley_efficiency_symmetry_null():
    rng = np.random.default_rng(0)
    v = _values(4, lambda S: 0.0)
    for m in range(1, 16):
        v[m] = rng.normal()
    phi = shapley_values(v, 4)
    assert phi.sum() == pytest.approx(v[-1], abs=1e-12)

    sym = _values(3, lambda S: 0.2 * len(S & {0, 1}) + 0.1 * (2 in S))
    phi = shapley_values(sym, 3)
    assert phi[0] == pytest.approx(phi[1])

    null = _values(3, lambda S: 0.4 * (0 in S) + 0.1 * (1 in S))
    assert shapley_values(null, 3)[2] == pytest.approx(0)


def test_shapley_splits_shared_gain_equally():
    v = _values(2, lambda S: 0.1 * (0 in S) + 0.2 * (1 in S) + 0.06 * ({0, 1} <= S))
    assert np.allclose(shapley_values(v, 2), [0.13, 0.23])
    assert interaction_values(v, 2)[0, 1] == pytest.approx(0.06)


def _leaky_classification(seed=7):
    """Patients with several rows, a random split, and 15 training rows copied into test."""
    rng = np.random.default_rng(seed)
    n_patients, per = 60, 5
    pid = np.repeat(np.arange(n_patients), per)
    signal = np.repeat(rng.normal(size=n_patients), per)
    x = signal + 0.3 * rng.normal(size=pid.size)
    y = (signal + rng.normal(size=pid.size) > 0).astype(int)
    data = pd.DataFrame({"pid": pid, "x": x, "x2": rng.normal(size=pid.size),
                         "day": np.arange(pid.size), "y": y})
    order = rng.permutation(len(data))
    train, test = order[:230], order[230:]
    copies = data.iloc[train[:15]]
    data = pd.concat([data, copies], ignore_index=True)
    test = np.concatenate([test, np.arange(300, 315)])
    return AuditState(data, "y", train, test, group_col="pid", time_col="day", seed=1)


def test_run_game_needs_at_most_eight_fits_and_is_efficient():
    state = _leaky_classification()
    detectors = [ExactDuplicateDetector(), NearDuplicateDetector(), GroupLeakageDetector(),
                 TemporalLeakageDetector(), TargetProxyDetector(confirmed=["x2"])]
    calls = []

    def predict(st):
        calls.append(1)
        return fit_predict(st, "binary")

    result = run_game(state, make_players(detectors), predict, get_metric("roc_auc", "binary"))
    assert len(result.players) == 5
    assert len(result.scores) == 32
    assert result.n_model_calls == len(calls) <= 8
    assert sum(result.shapley.values()) == pytest.approx(result.inflation, abs=1e-9)
    assert result.values[0] == 0
    table = result.coalition_table()
    assert table[-1]["fixes"] == result.players and table[0]["fixes"] == []


def test_run_game_is_reproducible():
    state = _leaky_classification()
    detectors = [ExactDuplicateDetector(), GroupLeakageDetector()]
    metric = get_metric("roc_auc", "binary")
    first = run_game(state, make_players(detectors), lambda s: fit_predict(s, "binary"), metric)
    second = run_game(state, make_players(detectors), lambda s: fit_predict(s, "binary"), metric)
    assert np.array_equal(first.scores, second.scores)


def test_predictions_only_mode_attributes_planted_duplicates():
    """Supplied predictions are perfect on duplicated rows and random elsewhere."""
    state = _leaky_classification()
    rng = np.random.default_rng(0)
    y = state.data["y"].to_numpy()
    dup_rows = ExactDuplicateDetector().leaking_rows(state)
    score = rng.uniform(size=len(state.data))
    score[dup_rows] = y[dup_rows]
    supplied = PredictionSet(rows=state.test_idx, y_true=y[state.test_idx],
                             proba=np.column_stack([1 - score, score])[state.test_idx], classes=np.array([0, 1]))

    def lookup(st):
        return supplied.subset(np.isin(supplied.rows, st.test_idx))

    players = make_players([ExactDuplicateDetector(), NearDuplicateDetector(), TargetProxyDetector()], "predictions")
    assert [p.name for p in players] == ["exact_duplicates", "near_duplicates"]
    result = run_game(state, players, lookup, get_metric("roc_auc", "binary"))
    assert result.n_model_calls == 1
    assert result.inflation > 0.05
    assert result.shapley["exact_duplicates"] > 0
    assert sum(result.shapley.values()) == pytest.approx(result.inflation, abs=1e-9)


def test_combined_group_and_temporal_split():
    state = _leaky_classification()
    players = make_players([GroupLeakageDetector(), TemporalLeakageDetector()])
    from leakdeflator.core.game import base_state
    both = base_state(state, players)
    assert set(both.train["pid"]).isdisjoint(set(both.test["pid"]))
    assert both.train["day"].max() < both.test["day"].min()


def test_run_game_with_no_players_and_cancel():
    state = _leaky_classification()
    metric = get_metric("roc_auc", "binary")
    empty = run_game(state, [], lambda s: fit_predict(s, "binary"), metric)
    assert empty.inflation == 0 and empty.shapley == {}

    cancel = threading.Event()
    cancel.set()
    with pytest.raises(AuditCancelled):
        run_game(state, make_players([ExactDuplicateDetector()]), lambda s: fit_predict(s, "binary"), metric,
                 cancel=cancel)


def test_progress_callback_reports_done():
    state = _leaky_classification()
    seen = []
    run_game(state, make_players([ExactDuplicateDetector()]), lambda s: fit_predict(s, "binary"),
             get_metric("roc_auc", "binary"), progress=lambda f, m: seen.append(f))
    assert seen[-1] == 1.0


def test_coalition_that_empties_test_set_scores_nan():
    data = pd.DataFrame({"pid": np.repeat([1, 2, 3, 4], 5), "x": np.arange(20.0), "y": [0, 1] * 10})
    state = AuditState(data, "y", np.arange(0, 20, 2), np.arange(1, 20, 2), group_col="pid")
    y = data["y"].to_numpy()
    supplied = PredictionSet(rows=state.test_idx, y_true=y[state.test_idx],
                             proba=np.full((10, 2), 0.5), classes=np.array([0, 1]))
    result = run_game(state, make_players([GroupLeakageDetector()], "predictions"),
                      lambda st: supplied.subset(np.isin(supplied.rows, st.test_idx)), get_metric("roc_auc", "binary"))
    assert np.isnan(result.corrected) and result.n_test[-1] == 0


def test_retraining_coalition_that_empties_test_set_scores_nan():
    # a time split followed by the group filter can leave no test rows; that must not crash
    data = pd.DataFrame({"pid": np.tile([1, 2, 3, 4], 10), "t": np.arange(40.0),
                         "x": np.random.default_rng(0).normal(size=40), "y": [0, 1, 1, 0] * 10})
    state = AuditState(data, "y", np.arange(0, 40, 2), np.arange(1, 40, 2), group_col="pid", time_col="t")
    players = make_players([GroupLeakageDetector(), TemporalLeakageDetector()])
    result = run_game(state, players, lambda s: fit_predict(s, "binary"), get_metric("roc_auc", "binary"))
    assert np.isnan(result.corrected) and result.n_test[-1] == 0
