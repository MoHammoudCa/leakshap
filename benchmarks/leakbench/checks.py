"""Independent checks that the clean bases are leak-free, without using LeakDeflator.

LeakDeflator's own audit of each clean base is a separate measurement (the "clean" scenario of every
dataset, reported as false alarms). These checks use only pandas and scikit-learn, so a clean base is
not declared clean by the tool under test. Per dataset and seed they report:

- exact duplicates: test rows equal to a training row (all feature columns);
- near duplicates: how close test rows are to their nearest training row, compared with how close
  training rows are to each other (a ratio near 1 means test rows are no closer than usual), and the
  share of test rows closer than 5% of the usual training distance;
- the strongest single feature: a depth-4 tree on one feature, trained on the training rows and scored
  on the test rows, next to the full model (scikit-learn's histogram gradient boosting);
- entity overlap (entity datasets) and time order (time datasets);
- identical feature columns.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .datasets import ENTITY, TARGET, TIME, dataset
from .plant import build

NEAR_SHARE = 0.05  # "near copy": closer than 5% of the median train-train neighbour distance


def _score(task: str, y_true, model, X) -> float:
    if task == "regression":
        return float(r2_score(y_true, model.predict(X)))
    proba = model.predict_proba(X)
    if task == "binary":
        return float(roc_auc_score(y_true, proba[:, 1]))
    return float(roc_auc_score(y_true, proba, multi_class="ovr", labels=model.classes_))


def _features(frame: pd.DataFrame, data) -> pd.DataFrame:
    X = frame.drop(columns=[c for c in (TARGET, ENTITY, TIME) if c in frame.columns])
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            X[col] = X[col].astype("category").cat.codes
    return X.astype(float)


def check_base(name: str, seed: int) -> dict:
    """The checks of one clean base (dataset and seed)."""
    data = dataset(name)
    built = build(name, {}, seed)
    frame = built.data
    split = np.asarray(built.split)
    train, test = split == "train", split == "test"
    X = _features(frame, data)
    y = frame[TARGET].to_numpy()
    row = {"dataset": name, "seed": seed, "rows": len(frame), "train": int(train.sum()), "test": int(test.sum())}

    keys = pd.util.hash_pandas_object(X, index=False).to_numpy()
    row["exact_duplicates"] = int(np.isin(keys[test], keys[train]).sum())

    mean, std = X[train].mean(), X[train].std().replace(0, 1).fillna(1)
    Z = ((X - mean) / std).fillna(0).to_numpy()
    reference = NearestNeighbors(n_neighbors=2).fit(Z[train])
    train_gap = reference.kneighbors(Z[train])[0][:, 1]
    test_gap = reference.kneighbors(Z[test], n_neighbors=1)[0][:, 0]
    usual = float(np.median(train_gap[train_gap > 0])) if (train_gap > 0).any() else 0.0
    row["near_ratio"] = float(np.median(test_gap) / usual) if usual else np.nan
    row["near_copies"] = int((test_gap < NEAR_SHARE * usual).sum()) if usual else 0

    tree = DecisionTreeRegressor if data.task == "regression" else DecisionTreeClassifier
    single = {}
    for col in X.columns:
        model = tree(max_depth=4, min_samples_leaf=5, random_state=0).fit(X.loc[train, [col]], y[train])
        single[col] = _score(data.task, y[test], model, X.loc[test, [col]])
    best = max(single, key=single.get)
    full = (HistGradientBoostingRegressor if data.task == "regression" else HistGradientBoostingClassifier)
    model = full(random_state=0).fit(X[train], y[train])
    row.update(best_feature=best, best_feature_score=single[best], full_model_score=_score(data.task, y[test], model, X[test]))

    if data.kind == "entity":
        row["entities_in_both"] = len(set(frame.loc[train, ENTITY]) & set(frame.loc[test, ENTITY]))
    if data.kind == "time":
        row["time_ordered"] = bool(frame.loc[train, TIME].max() < frame.loc[test, TIME].min())

    columns = X.T.drop_duplicates()
    row["identical_columns"] = len(X.columns) - len(columns)
    return row


def check_all(names, seeds) -> pd.DataFrame:
    return pd.DataFrame([check_base(name, seed) for name in names for seed in seeds])


def summarise_checks(table: pd.DataFrame) -> str:
    lines = ["# Clean-base checks (independent of LeakDeflator)", "",
             "Worst value over seeds. Near ratio: median distance from a test row to its nearest training row "
             "divided by the median distance between neighbouring training rows.", "",
             "| Dataset | Exact copies | Near copies | Near ratio (lowest) | Strongest feature | Its score | Full model "
             "| Entities in both | Time ordered | Identical columns |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, g in table.groupby("dataset", sort=False):
        top = g.loc[g["best_feature_score"].idxmax()]
        both = int(g["entities_in_both"].max()) if "entities_in_both" in g and g["entities_in_both"].notna().any() else "-"
        ordered = ("yes" if g["time_ordered"].all() else "no") if "time_ordered" in g and g["time_ordered"].notna().any() else "-"
        lines.append(f"| {name} | {g['exact_duplicates'].max()} | {g['near_copies'].max()} | {g['near_ratio'].min():.2f} | "
                     f"{top['best_feature']} | {top['best_feature_score']:.3f} | {g['full_model_score'].mean():.3f} | "
                     f"{both} | {ordered} | {g['identical_columns'].max()} |")
    return "\n".join(lines)
