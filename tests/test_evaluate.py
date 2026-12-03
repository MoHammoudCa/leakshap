import numpy as np
import pandas as pd
import pytest

from leakdeflator.core.errors import InputError
from leakdeflator.core.evaluate import PredictionSet, detect_task, fit_predict, get_metric
from leakdeflator.core.state import AuditState


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (["a", "b", "a", "b"], "binary"),
        ([True, False, True, False], "binary"),
        ([0, 1, 2, 0, 1, 2], "multiclass"),
        (["x", "y", "z", "x"], "multiclass"),
        ([0.1, 0.5, 2.3, 7.7], "regression"),
        (list(range(50)), "regression"),
    ],
)
def test_detect_task(values, expected):
    assert detect_task(pd.Series(values)) == expected


def test_detect_task_single_value():
    with pytest.raises(InputError, match="only one distinct value"):
        detect_task(pd.Series([1, 1, 1]))


def test_get_metric_auto_and_errors():
    assert get_metric("auto", "binary").name == "roc_auc"
    assert get_metric("auto", "regression").name == "r2"
    with pytest.raises(InputError, match="Unknown metric"):
        get_metric("nope", "binary")
    with pytest.raises(InputError, match="does not apply"):
        get_metric("r2", "binary")


def test_gain_sign_convention():
    assert get_metric("roc_auc", "binary").gain(0.9, 0.8) == pytest.approx(0.1)
    assert get_metric("mae", "regression").gain(1.0, 1.5) == pytest.approx(0.5)


def test_metric_undefined_returns_nan():
    ps = PredictionSet(rows=np.arange(3), y_true=np.array([1, 1, 1]),
                       proba=np.array([[0.2, 0.8]] * 3), classes=np.array([0, 1]))
    assert np.isnan(get_metric("roc_auc", "binary")(ps))
    assert np.isnan(get_metric("accuracy", "binary")(ps.subset(np.zeros(3, dtype=bool))))


def test_prediction_subset_and_labels():
    ps = PredictionSet(rows=np.arange(4), y_true=np.array([0, 1, 0, 1]),
                       proba=np.array([[0.9, 0.1], [0.2, 0.8], [0.4, 0.6], [0.7, 0.3]]), classes=np.array([0, 1]))
    assert list(ps.predicted_labels()) == [0, 1, 1, 0]
    assert len(ps.subset(np.array([True, False, True, False]))) == 2
    assert get_metric("accuracy", "binary")(ps) == pytest.approx(0.5)


def _classification_state(seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(300, 3))
    y = (x[:, 0] + 0.5 * rng.normal(size=300) > 0).astype(int)
    data = pd.DataFrame(x, columns=["a", "b", "c"]).assign(colour=rng.choice(["red", "blue"], 300), y=y)
    return AuditState(data, "y", np.arange(220), np.arange(220, 300))


def test_fit_predict_classification_scores_well():
    state = _classification_state()
    ps = fit_predict(state, "binary")
    assert ps.proba.shape == (80, 2)
    assert get_metric("roc_auc", "binary")(ps) > 0.75


def test_fit_predict_regression_and_linear():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(200, 2))
    data = pd.DataFrame(x, columns=["a", "b"]).assign(when=pd.date_range("2024-01-01", periods=200), y=3 * x[:, 0])
    state = AuditState(data, "y", np.arange(150), np.arange(150, 200))
    ps = fit_predict(state, "regression", kind="linear")
    assert get_metric("r2", "regression")(ps) > 0.95


def test_fit_predict_is_reproducible():
    state = _classification_state()
    first = fit_predict(state, "binary").proba
    second = fit_predict(state, "binary").proba
    assert np.array_equal(first, second)


def test_fit_predict_needs_two_classes_in_train():
    data = pd.DataFrame({"a": range(10), "y": [0] * 8 + [1] * 2})
    with pytest.raises(InputError, match="only one target value"):
        fit_predict(AuditState(data, "y", np.arange(8), np.arange(8, 10)), "binary")
