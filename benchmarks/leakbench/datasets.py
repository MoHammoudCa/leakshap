"""LeakBench's datasets: loaders and the record of where each one comes from."""
from __future__ import annotations

import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, make_classification


def load(name: str) -> tuple[pd.DataFrame, pd.Series, str]:
    if name == "breast_cancer":
        X, y = load_breast_cancer(return_X_y=True, as_frame=True)
        return X, y, "binary"
    if name == "digits":
        X, y = load_digits(return_X_y=True, as_frame=True)
        return X.loc[:, X.std() > 0], (y >= 5).astype(int), "binary"
    if name == "diabetes":
        X, y = load_diabetes(return_X_y=True, as_frame=True)
        return X, y, "regression"
    X, y = make_classification(n_samples=1500, n_features=10, n_informative=5, weights=[0.85], random_state=0)
    return pd.DataFrame(X, columns=[f"f{i}" for i in range(10)]), pd.Series(y), "binary"
