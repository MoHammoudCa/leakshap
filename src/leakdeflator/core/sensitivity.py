from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.model_selection import KFold, StratifiedKFold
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

    ci = paired_interval(metric, leaky_preds, correct_preds, state.rng(STREAM_BOOTSTRAP + 100), n_boot)
    if ci is None:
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


def paired_interval(metric, leaky: PredictionSet, correct: PredictionSet, rng, n_boot: int):
    """95% interval of the difference between two sets of predictions for the same rows (None: no draw)."""
    differences = []
    for _ in range(n_boot):
        rows = rng.integers(0, len(leaky), len(leaky))
        d = metric.gain(metric(leaky.subset(rows)), metric(correct.subset(rows)))
        if np.isfinite(d):
            differences.append(d)
    if not differences:
        return None
    lo, hi = np.percentile(differences, [2.5, 97.5])
    return float(lo), float(hi)


# --- a leak the script check read from the code, measured on the audited data ---

IMPUTE_SCALE = {"StandardScaler", "MinMaxScaler", "RobustScaler", "MaxAbsScaler", "PowerTransformer",
                "QuantileTransformer", "KBinsDiscretizer", "SimpleImputer", "KNNImputer", "IterativeImputer",
                "Imputer", "scale", "minmax_scale", "robust_scale", "maxabs_scale", "power_transform",
                "quantile_transform"}
SELECT = {"SelectKBest", "SelectPercentile", "SelectFromModel", "SelectFpr", "SelectFdr", "SelectFwe",
          "GenericUnivariateSelect", "VarianceThreshold", "RFE", "RFECV", "SequentialFeatureSelector"}
REDUCE = {"PCA", "IncrementalPCA", "KernelPCA", "SparsePCA", "TruncatedSVD", "FastICA", "FactorAnalysis", "NMF"}
ROWS_SPLIT, ROWS_FOLDS = "test rows", "cross-validation folds of the training rows"
FOLDS = 5
TREES_AND_SCALING = ("The tool's model is built from trees, which scaling does not change, so this number shows "
                     "the imputation only. A linear or distance-based model can react more: run the audit with "
                     "the linear model to see.")


def family_of(step: str | None) -> str | None:
    """Which of the tool's own steps can stand in for a step named in a script (None: none can)."""
    for family, names in (("impute_scale", IMPUTE_SCALE), ("select", SELECT), ("reduce", REDUCE)):
        if step in names:
            return family
    return None


@dataclass(frozen=True)
class StepEffect:
    """What fitting a step too early did to the score, measured with the tool's reference model."""

    rule: str
    step: str | None
    family: str | None
    measured: bool
    metric: str = ""
    leaky: float | None = None
    correct: float | None = None
    delta: float | None = None
    delta_ci: tuple | None = None
    rows: str = ""          # the rows the two scores are computed on
    stand_in: str = ""      # the step the tool ran in place of the script's own
    reason: str = ""        # why it was not measured
    note: str = ""          # what limits the number

    def to_dict(self) -> dict:
        out = asdict(self)
        out["delta_ci"] = None if self.delta_ci is None else list(self.delta_ci)
        return out


def effect_sentence(effect: dict) -> str:
    """What a code leak did to the score, in one sentence."""
    if not effect["measured"]:
        return f"Not measured. {effect['reason']}"
    def signed(value: float) -> str:
        return f"{round(value, 3) + 0.0:+.3f}"      # no "-0.000"

    text = (f"Measured with the tool's own model ({effect['stand_in']}, {effect['rows']}): {effect['metric']} "
            f"{effect['leaky']:.3f} with the step fitted too early, {effect['correct']:.3f} fitted correctly, "
            f"a difference of {signed(effect['delta'])}")
    if effect["delta_ci"] is not None:
        text += f" (95% interval {signed(effect['delta_ci'][0])} to {signed(effect['delta_ci'][1])})"
    return text + "." + (f" {effect['note']}" if effect.get("note") else "")


def step_effect(state, task, metric, rule: str, step: str | None, model: str = "boosting",
                n_boot: int = 500) -> StepEffect:
    """Run a step both ways and compare the scores.

    S1 and S2: the step is fitted on all rows, as the script did, and on the training rows only. Both models
    are scored on the same test rows. S3: the step is fitted on all training rows before 5-fold
    cross-validation, and inside every fold.

    The script is not run. The tool's own step of the same kind stands in for the script's: its imputation
    and scaling, SelectKBest, or PCA. For selection and reduction the imputation and scaling are the same on
    both sides, so the difference is the step alone.
    """
    family = "select" if rule == "S2" else family_of(step)
    if family is None:
        return StepEffect(rule, step, None, False, reason=f"The tool has no step of its own to run in place of "
                                                          f"{step or 'this step'}, so its effect is not measured.")
    X = prepare_features(state.data[state.feature_columns])
    y = state.data[state.target].to_numpy()
    seed = state.child_seed(STREAM_MODEL)
    in_folds = rule == "S3"
    fit_rows = state.train_idx
    all_rows = fit_rows if in_folds else np.arange(len(X))

    def new_steps():
        pipeline = build_pipeline(X, task, kind=model, seed=seed)
        return pipeline.named_steps["preprocess"], pipeline.named_steps["model"]

    if in_folds:
        parts = folds_of(y[fit_rows], task, seed)
        if parts is None:
            return StepEffect(rule, step, family, False, reason=f"A class has fewer than {FOLDS} training rows, "
                                                                f"so the folds cannot be built.")
        parts = [(fit_rows[a], fit_rows[b]) for a, b in parts]
    else:
        parts = [(state.train_idx, state.test_idx)]

    if family == "impute_scale":
        stand_in = "imputation and scaling"
        early, _ = new_steps()
        early.fit(X.iloc[all_rows])

        def both_ways(train):
            late, _ = new_steps()
            late.fit(X.iloc[train])
            return early.transform, late.transform
    else:
        shared, _ = new_steps()             # the same on both sides: fitted where no held-out row is seen
        shared.fit(X.iloc[fit_rows])
        Z = np.asarray(shared.transform(X))
        width = Z.shape[1]
        if family == "select":
            keep = min(20, max(1, width // 2))
            stand_in = f"SelectKBest keeping {keep} of {width} features"
            score_func = f_regression if task == "regression" else f_classif

            def new_step():
                return SelectKBest(score_func, k=keep)
        else:
            keep = min(10, max(1, width // 2))
            stand_in = f"PCA keeping {keep} of {width} components"

            def new_step():
                return PCA(n_components=keep, random_state=seed)
        early_step = new_step().fit(Z[all_rows], y[all_rows])

        def both_ways(train):
            late_step = new_step().fit(Z[train], y[train])
            return (lambda frame: early_step.transform(Z[frame.index]),
                    lambda frame: late_step.transform(Z[frame.index]))

    X = X.reset_index(drop=True)
    predictions = {"leaky": [], "correct": []}
    for train, held_out in parts:
        for name, transform in zip(("leaky", "correct"), both_ways(train)):
            _, estimator = new_steps()
            estimator.fit(transform(X.iloc[train]), y[train])
            features = transform(X.iloc[held_out])
            if task == "regression":
                predictions[name].append((held_out, estimator.predict(features), None))
            else:
                predictions[name].append((held_out, estimator.predict_proba(features), estimator.classes_))

    def together(parts_) -> PredictionSet:
        rows = np.concatenate([part[0] for part in parts_])
        values = np.concatenate([part[1] for part in parts_])
        if task == "regression":
            return PredictionSet(rows=rows, y_true=y[rows], values=values)
        return PredictionSet(rows=rows, y_true=y[rows], proba=values, classes=parts_[0][2])

    leaky, correct = together(predictions["leaky"]), together(predictions["correct"])
    leaky_score, correct_score = float(metric(leaky)), float(metric(correct))
    interval = paired_interval(metric, leaky, correct, state.rng(STREAM_BOOTSTRAP + 101), n_boot)
    note = TREES_AND_SCALING if family == "impute_scale" and model == "boosting" else ""
    return StepEffect(rule, step, family, True, metric=metric.name, leaky=leaky_score, correct=correct_score,
                      delta=float(metric.gain(leaky_score, correct_score)), delta_ci=interval,
                      rows=ROWS_FOLDS if in_folds else ROWS_SPLIT, stand_in=stand_in, note=note)


def folds_of(y, task, seed):
    """Positions of the training and held-out part of each fold (None when a class is too small)."""
    if task == "regression":
        return list(KFold(FOLDS, shuffle=True, random_state=seed).split(y))
    _, counts = np.unique(y, return_counts=True)
    if counts.min() < FOLDS:
        return None
    return list(StratifiedKFold(FOLDS, shuffle=True, random_state=seed).split(y, y))
