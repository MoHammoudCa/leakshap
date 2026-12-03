import numpy as np
import pandas as pd
import pytest
from test_audit import _write_case
from test_cluster_bootstrap import grouped_data

from leakdeflator import Audit, InputError
from leakdeflator.core.detectors import TargetProxyDetector, batch_confounding
from leakdeflator.core.evaluate import chance_score, get_metric
from leakdeflator.core.state import AuditState


def _wide_proxy_state(n_noise=80):
    rng = np.random.default_rng(3)
    n = 300
    y = rng.integers(0, 2, n)
    data = pd.DataFrame(rng.normal(size=(n, n_noise)), columns=[f"noise{i}" for i in range(n_noise)])
    data["leak"] = y + 0.01 * rng.normal(size=n)
    data["y"] = y
    return AuditState(data, "y", np.arange(220), np.arange(220, 300))


def test_quick_screen_keeps_the_proxy_and_limits_tree_checks():
    result = TargetProxyDetector(max_tree_features=10, check_full_model=False).scores(_wide_proxy_state())
    assert len(result["scores"]) == 10
    assert len(result["screened_out"]) == 71
    assert result["flagged"] == ["leak"]


def test_quick_score_values():
    y = np.array([0, 0, 1, 1])
    perfect = np.column_stack([[0.1, 0.2, 0.8, 0.9], np.zeros(4)])
    inverted = np.column_stack([[0.9, 0.8, 0.2, 0.1], np.zeros(4)])
    assert TargetProxyDetector.quick_score(perfect, y, "binary") == pytest.approx(1.0)
    assert TargetProxyDetector.quick_score(inverted, y, "binary") == pytest.approx(1.0)
    assert TargetProxyDetector.quick_score(np.array([[0], [1], [0], [1]]), y, "binary") == 1.0
    assert TargetProxyDetector.quick_score(perfect, np.array([1.0, 2.0, 3.0, 4.0]), "regression") == pytest.approx(1.0)


def test_batch_confounding_detects_uneven_sites():
    sites = np.array(["A"] * 150 + ["B"] * 150)
    data = pd.DataFrame({"site": sites, "x": np.arange(300.0), "y": [0, 1] * 150})
    uneven = AuditState(data, "y", np.arange(150), np.arange(150, 300))
    finding = batch_confounding(uneven, "site")
    assert finding.detected and finding.details["cramers_v"] > 0.9
    assert finding.details["test_only_batches"] == ["B"]

    shuffled = np.random.default_rng(0).permutation(300)
    even = AuditState(data, "y", shuffled[:150], shuffled[150:])
    assert not batch_confounding(even, "site").detected


def test_batch_confounding_single_value():
    data = pd.DataFrame({"site": ["A"] * 10, "y": [0, 1] * 5})
    state = AuditState(data, "y", np.arange(6), np.arange(6, 10))
    assert not batch_confounding(state, "site").detected


@pytest.mark.parametrize(
    ("name", "task", "y", "expected"),
    [
        ("roc_auc", "binary", [0, 1, 1, 1], 0.5),
        ("accuracy", "binary", [0, 1, 1, 1], 0.75),
        ("balanced_accuracy", "multiclass", [0, 1, 2, 2], 1 / 3),
        ("r2", "regression", [1.0, 2.0, 3.0], 0.0),
        ("mae", "regression", [1.0, 2.0, 3.0], 2 / 3),
        ("f1", "binary", [0, 1], None),
    ],
)
def test_chance_score(name, task, y, expected):
    value = chance_score(get_metric(name, task), y)
    assert value == pytest.approx(expected) if expected is not None else value is None


def test_audit_reports_repeats_chance_and_batch(tmp_path):
    case = _write_case(tmp_path)
    audit = Audit.from_files(case / "data.csv", split=case / "split.csv", target="y", group_col="pid", id_col="uid")
    findings = {f.leak_type: f for f in audit.detect(batch_col="pid")}
    assert "batch_confounding" in findings
    audit.confirm_proxies([])
    result = audit.quantify(n_boot=50)
    assert result.repeats is not None and len(result.repeats.seeds) == 5
    assert result.chance == 0.5
    assert "batch_confounding" not in result.shapley
    text = result.summary()
    assert "Across 5 seeds" in text and "no skill" in text
    assert result.to_dict()["scores"]["chance"] == 0.5


def test_no_repeats_in_predictions_mode(tmp_path):
    case = _write_case(tmp_path)
    audit = Audit.from_files(case / "data.csv", split=case / "split.csv", target="y", id_col="uid",
                             predictions=case / "preds.csv")
    assert audit.quantify(n_boot=0).repeats is None


def test_unknown_batch_column(tmp_path):
    case = _write_case(tmp_path)
    audit = Audit.from_files(case / "data.csv", split=case / "split.csv", target="y", id_col="uid")
    with pytest.raises(InputError, match="batch column"):
        audit.detect(batch_col="nope")


@pytest.mark.parametrize("name", ["roc_auc", "accuracy", "r2", "mae", "rmse"])
def test_weighted_scores_match_scikit_learn(name):
    from leakdeflator.core.evaluate import PredictionSet, weighted_scores

    rng = np.random.default_rng(4)
    n = 60
    if name in ("roc_auc", "accuracy"):
        y = rng.integers(0, 2, n)
        p = np.round(rng.uniform(size=n), 1)
        ps = PredictionSet(rows=np.arange(n), y_true=y, proba=np.column_stack([1 - p, p]), classes=np.array([0, 1]))
        metric = get_metric(name, "binary")
    else:
        y = rng.normal(size=n)
        ps = PredictionSet(rows=np.arange(n), y_true=y, values=y + rng.normal(size=n))
        metric = get_metric(name, "regression")
    weights = rng.integers(0, 3, size=(20, n))
    fast = weighted_scores(metric, ps, weights)
    slow = [metric(ps.subset(np.repeat(np.arange(n), row))) for row in weights]
    assert np.allclose(fast, slow)


def test_weighted_auc_is_nan_with_one_class():
    from leakdeflator.core.evaluate import PredictionSet, weighted_scores

    ps = PredictionSet(rows=np.arange(4), y_true=np.array([0, 0, 1, 1]),
                       proba=np.full((4, 2), 0.5), classes=np.array([0, 1]))
    result = weighted_scores(get_metric("roc_auc", "binary"), ps, np.array([[1, 1, 0, 0], [1, 0, 1, 0]]))
    assert np.isnan(result[0]) and result[1] == pytest.approx(0.5)


def test_smallest_fix_set():
    from leakdeflator.core.game import GameResult

    def game(values):
        return GameResult(players=["a", "b", "c"], kinds=["test_filter"] * 3, metric="roc_auc",
                          scores=np.zeros(8), values=np.array(values, dtype=float), n_train=np.zeros(8),
                          n_test=np.zeros(8), n_model_calls=1, shapley={}, interactions={}, alone={},
                          leave_one_out={})

    best = game([0, 0.01, 0.095, 0.096, 0.0, 0.02, 0.097, 0.1]).smallest_fix_set(0.9)
    assert best["fixes"] == ["b"] and best["share_removed"] == pytest.approx(0.95)
    assert game([0, 0.03, 0.03, 0.06, 0.03, 0.06, 0.06, 0.1]).smallest_fix_set(0.9)["fixes"] == ["a", "b", "c"]
    assert game([0] * 8).smallest_fix_set() is None


def test_warning_when_corrected_model_is_worse_than_no_skill():
    audit = Audit(grouped_data())
    audit.detect()
    result = audit.quantify(n_boot=0, n_repeats=0)
    assert result.corrected < 0
    assert any("worse than a model with no skill" in w for w in result.warnings)
    assert not any("barely better" in w for w in result.warnings)
