import numpy as np
import pytest
from test_game import _leaky_classification

from leakdeflator.core.detectors import ExactDuplicateDetector, GroupLeakageDetector, NearDuplicateDetector
from leakdeflator.core.evaluate import PredictionSet, fit_predict, get_metric
from leakdeflator.core.game import make_players, run_game
from leakdeflator.core.uncertainty import bootstrap_game, random_removal_baseline, seed_repeats

AUC = get_metric("roc_auc", "binary")


def _supplied(state, perfect_on_duplicates=True, seed=0):
    rng = np.random.default_rng(seed)
    y = state.data["y"].to_numpy()
    score = rng.uniform(size=len(state.data))
    if perfect_on_duplicates:
        dup = ExactDuplicateDetector().leaking_rows(state)
        score[dup] = y[dup]
    return PredictionSet(rows=state.test_idx, y_true=y[state.test_idx],
                         proba=np.column_stack([1 - score, score])[state.test_idx], classes=np.array([0, 1]))


def _lookup(supplied):
    return lambda st: supplied.subset(np.isin(supplied.rows, st.test_idx))


def test_bootstrap_intervals_contain_point_estimates():
    state = _leaky_classification()
    players = make_players([ExactDuplicateDetector(), GroupLeakageDetector()])
    game = run_game(state, players, lambda s: fit_predict(s, "binary"), AUC)
    boot = bootstrap_game(game, AUC, state, n_boot=200)
    assert boot.n_used > 150
    lo, hi = boot.inflation_ci
    assert lo <= game.inflation <= hi
    for name, (a, b) in boot.shapley_ci.items():
        assert a <= b
    assert np.allclose(boot.shapley_samples.sum(axis=1), boot.inflation_samples)


def test_bootstrap_is_reproducible():
    state = _leaky_classification()
    game = run_game(state, make_players([ExactDuplicateDetector()], "predictions"), _lookup(_supplied(state)), AUC)
    first = bootstrap_game(game, AUC, state, n_boot=100)
    second = bootstrap_game(game, AUC, state, n_boot=100)
    assert first.inflation_ci == second.inflation_ci


def test_random_removal_baseline_flags_real_leak():
    state = _leaky_classification()
    players = make_players([ExactDuplicateDetector(), NearDuplicateDetector()], "predictions")
    game = run_game(state, players, _lookup(_supplied(state)), AUC)
    base = random_removal_baseline(game, AUC, state, n_draws=200)
    assert base.n_removed == 15
    assert base.significant and base.p_value < 0.05


def test_random_removal_baseline_not_significant_without_leak():
    state = _leaky_classification()
    players = make_players([ExactDuplicateDetector()], "predictions")
    game = run_game(state, players, _lookup(_supplied(state, perfect_on_duplicates=False)), AUC)
    base = random_removal_baseline(game, AUC, state, n_draws=200)
    assert not base.significant


def test_random_removal_baseline_only_for_filter_games():
    state = _leaky_classification()
    game = run_game(state, make_players([GroupLeakageDetector()]), lambda s: fit_predict(s, "binary"), AUC)
    assert random_removal_baseline(game, AUC, state) is None


def test_seed_repeats_spread():
    state = _leaky_classification()
    players = make_players([ExactDuplicateDetector(), GroupLeakageDetector()])
    rep = seed_repeats(state, players, lambda s: fit_predict(s, "binary"), AUC, n_repeats=3)
    assert len(rep.seeds) == 3 and len(set(rep.seeds)) == 3
    summary = rep.summary()
    assert set(summary) == {"inflation", "exact_duplicates", "group_leakage"}
    assert np.allclose(rep.shapley["exact_duplicates"] + rep.shapley["group_leakage"], rep.inflation)
    assert summary["group_leakage"][1] >= 0


@pytest.mark.parametrize("n_boot", [0])
def test_bootstrap_with_zero_replicates(n_boot):
    state = _leaky_classification()
    game = run_game(state, make_players([ExactDuplicateDetector()], "predictions"), _lookup(_supplied(state)), AUC)
    boot = bootstrap_game(game, AUC, state, n_boot=n_boot)
    assert boot.n_used == 0 and np.isnan(boot.inflation_ci[0])
