"""A small SMOTE, used to re-apply oversampling to training rows only.

LeakDeflator's own implementation, so the package does not depend on imbalanced-learn.
"""
from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors


def smote_resample(X: np.ndarray, y: np.ndarray, targets: dict, rng: np.random.Generator,
                   k: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Add synthetic rows so each class in `targets` reaches its share of the largest class.

    `targets` maps a class label (as text) to its wanted size relative to the largest class,
    for example {"1": 1.0} makes class 1 as large as the largest class. Each new row lies on
    the line between a real row of that class and one of its k nearest neighbours of the
    same class. The original rows are kept first, in order.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    labels = y.astype(str)
    largest = max(int((labels == label).sum()) for label in np.unique(labels))
    new_X, new_y = [X], [y]
    for label, ratio in targets.items():
        members = np.flatnonzero(labels == str(label))
        n_new = int(round(ratio * largest)) - len(members)
        if n_new <= 0 or len(members) < 2:
            continue
        points = X[members]
        k_eff = min(k, len(members) - 1)
        neighbours = NearestNeighbors(n_neighbors=k_eff + 1).fit(points).kneighbors(points)[1][:, 1:]
        base = rng.integers(0, len(members), n_new)
        partner = neighbours[base, rng.integers(0, k_eff, n_new)]
        gap = rng.uniform(size=(n_new, 1))
        new_X.append(points[base] + gap * (points[partner] - points[base]))
        new_y.append(np.repeat(y[members[0]], n_new))
    return np.vstack(new_X), np.concatenate(new_y)
