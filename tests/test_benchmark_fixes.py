import numpy as np
import pandas as pd

from leakdeflator import AuditState, HiddenGroupDetector, TargetProxyDetector


def test_exact_duplicates_do_not_look_like_hidden_groups():
    rng = np.random.default_rng(0)
    n = 400
    data = pd.DataFrame(rng.integers(0, 17, size=(n, 6)), columns=[f"p{i}" for i in range(6)])
    data["x"] = rng.normal(size=n)
    data["y"] = rng.integers(0, 2, n)
    copies = data.sample(150, random_state=0)
    data = pd.concat([data, copies], ignore_index=True)
    train = np.arange(n)
    test = np.arange(n, len(data))
    state = AuditState(data, "y", train, test)
    assert HiddenGroupDetector().search(state) is None


def test_proxy_found_despite_group_leakage():
    rng = np.random.default_rng(1)
    n_entities, repeats = 120, 8
    base = pd.DataFrame(rng.normal(size=(n_entities, 5)), columns=[f"f{i}" for i in range(5)])
    base["y"] = base["f0"] + rng.normal(scale=1.0, size=n_entities)
    base["entity"] = np.arange(n_entities)
    data = base.loc[base.index.repeat(repeats)].reset_index(drop=True)
    data[[f"f{i}" for i in range(5)]] += rng.normal(scale=0.05, size=(len(data), 5))
    data["proxy"] = data["y"] + rng.normal(scale=0.3 * data["y"].std(), size=len(data))
    order = rng.permutation(len(data))
    state = AuditState(data, "y", np.sort(order[:700]), np.sort(order[700:]), group_col="entity")
    assert "proxy" in TargetProxyDetector().detect(state).details["flagged"]


def test_smooth_measurements_are_not_hidden_ids():
    from sklearn.datasets import load_digits
    X, y = load_digits(return_X_y=True, as_frame=True)
    data = X.loc[:, X.std() > 0].iloc[:500].copy()
    data["y"] = (y.iloc[:500] >= 5).astype(int).to_numpy()
    state = AuditState(data, "y", np.arange(375), np.arange(375, 500))
    assert HiddenGroupDetector().search(state) is None
