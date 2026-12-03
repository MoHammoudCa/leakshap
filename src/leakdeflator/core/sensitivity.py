from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.pipeline import Pipeline

from leakdeflator.core.evaluate import PredictionSet, build_pipeline, prepare_features
from leakdeflator.core.state import STREAM_BOOTSTRAP, STREAM_MODEL


@dataclass
class SensitivityResult:
    """The same model scored with leaky and with correct preprocessing."""

    metric: str
    leaky: float
    correct: float
    delta: float
    delta_ci: tuple[float, float]
    k_selected: int
    n_encoded_features: int

    @property
    def selection_active(self) -> bool:
        """False when every feature was kept, so only imputation and scaling differ."""
        return self.k_selected < self.n_encoded_features


def preprocessing_sensitivity(state, task, metric, k: int = 20, model: str = "boosting",
                              n_boot: int = 500) -> SensitivityResult:
    """How much could preprocessing leakage change the score?

    Leaky: imputation, scaling and feature selection are fitted on all rows (selection
    also sees the test labels). Correct: the same steps are fitted on training rows only.
    Both are scored on the same test rows, with a paired bootstrap interval.
    """
    X = prepare_features(state.data[state.feature_columns])
    y = state.data[state.target].to_numpy()
    train, test = state.train_idx, state.test_idx
    seed = state.child_seed(STREAM_MODEL)
    score_func = f_regression if task == "regression" else f_classif

    def new_steps():
        pipeline = build_pipeline(X, task, kind=model, seed=seed)
        return pipeline.named_steps["preprocess"], pipeline.named_steps["model"]

    def to_predictions(fitted, X_test) -> PredictionSet:
        if task == "regression":
            return PredictionSet(rows=test, y_true=y[test], values=fitted.predict(X_test))
        return PredictionSet(rows=test, y_true=y[test], proba=fitted.predict_proba(X_test),
                             classes=fitted.classes_)

    preprocess, _ = new_steps()
    n_encoded = preprocess.fit_transform(X.iloc[train]).shape[1]
    k = max(1, min(k, n_encoded))

    preprocess, leaky_model = new_steps()
    Z = preprocess.fit_transform(X)
    Z = SelectKBest(score_func, k=k).fit_transform(Z, y)
    leaky_model.fit(Z[train], y[train])
    leaky_preds = to_predictions(leaky_model, Z[test])

    preprocess, correct_model = new_steps()
    correct = Pipeline([
        ("preprocess", preprocess),
        ("select", SelectKBest(score_func, k=k)),
        ("model", correct_model),
    ])
    correct.fit(X.iloc[train], y[train])
    correct_preds = to_predictions(correct_model, correct[:-1].transform(X.iloc[test]))

    leaky_score = metric(leaky_preds)
    correct_score = metric(correct_preds)

    rng = state.rng(STREAM_BOOTSTRAP + 100)
    differences = []
    for _ in range(n_boot):
        rows = rng.integers(0, len(test), len(test))
        d = metric.gain(metric(leaky_preds.subset(rows)), metric(correct_preds.subset(rows)))
        if np.isfinite(d):
            differences.append(d)
    if differences:
        lo, hi = np.percentile(differences, [2.5, 97.5])
        ci = (float(lo), float(hi))
    else:
        ci = (float("nan"), float("nan"))

    return SensitivityResult(
        metric=metric.name,
        leaky=leaky_score,
        correct=correct_score,
        delta=metric.gain(leaky_score, correct_score),
        delta_ci=ci,
        k_selected=k,
        n_encoded_features=int(n_encoded),
    )
