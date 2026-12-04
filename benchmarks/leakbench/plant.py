"""Planting leaks of known strength in a clean dataset."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from .datasets import load


STRENGTH = {
    "dup": {"low": 0.10, "high": 0.40},
    "group": {"low": 3, "high": 8},
    "proxy": {"low": 1.5, "high": 0.4},
    "smote": {"low": 0.5, "high": 1.0},
}


def smote(X: np.ndarray, n_new: int, rng, k: int = 5) -> np.ndarray:
    neighbours = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)[1][:, 1:]
    base = rng.integers(0, len(X), n_new)
    partner = neighbours[base, rng.integers(0, k, n_new)]
    return X[base] + rng.uniform(size=(n_new, 1)) * (X[partner] - X[base])


def build(dataset: str, leaks: dict, seed: int, n_base: int = 500):
    """Return (data, split labels, group column) with the given leaks planted."""
    rng = np.random.default_rng(seed)
    X, y, task = load(dataset)
    keep = rng.choice(len(X), size=min(n_base, len(X)), replace=False)
    data = X.iloc[keep].reset_index(drop=True).astype(float)
    data["y"] = y.iloc[keep].to_numpy()
    data["entity"] = np.arange(len(data))

    if "group" in leaks:
        repeats = STRENGTH["group"][leaks["group"]]
        features = [c for c in data.columns if c not in ("y", "entity")]
        noise = 0.05 * data[features].std().to_numpy()
        copies = data.loc[data.index.repeat(repeats)].reset_index(drop=True)
        copies[features] += rng.normal(size=(len(copies), len(features))) * noise
        data = copies

    if "smote" in leaks and task != "regression":
        features = [c for c in data.columns if c not in ("y", "entity")]
        counts = data["y"].value_counts()
        minority = counts.idxmin()
        n_new = int((counts.max() - counts.min()) * STRENGTH["smote"][leaks["smote"]])
        synthetic = smote(data.loc[data["y"] == minority, features].to_numpy(), n_new, rng)
        extra = pd.DataFrame(synthetic, columns=features)
        extra["y"] = minority
        extra["entity"] = data["entity"].max() + 1 + np.arange(n_new)
        data = pd.concat([data, extra], ignore_index=True)

    if "proxy" in leaks:
        spread = data["y"].std()
        data["proxy"] = data["y"] + rng.normal(size=len(data)) * spread * STRENGTH["proxy"][leaks["proxy"]]

    split = np.where(rng.uniform(size=len(data)) < 0.75, "train", "test")

    if "dup" in leaks:
        train_rows = np.flatnonzero(split == "train")
        n_copy = int(STRENGTH["dup"][leaks["dup"]] * (split == "test").sum())
        copies = data.iloc[rng.choice(train_rows, size=n_copy, replace=False)]
        data = pd.concat([data, copies], ignore_index=True)
        split = np.concatenate([split, ["test"] * n_copy])

    group_col = "entity" if "group" in leaks else None
    if group_col is None:
        data = data.drop(columns=["entity"])
    return data, list(split), group_col, task
