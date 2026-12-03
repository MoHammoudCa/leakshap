import numpy as np
import pandas as pd

from leakdeflator import AuditState, TargetProxyDetector


def weak_features_with_proxy(n=1500, flip=0.08, with_proxy=True, seed=0):
    rng = np.random.default_rng(seed)
    data = pd.DataFrame(rng.normal(size=(n, 5)), columns=[f"f{i}" for i in range(5)])
    data["y"] = (0.6 * data["f0"] + rng.normal(size=n) > 0).astype(int)
    if with_proxy:
        flipped = rng.uniform(size=n) < flip
        data["proxy"] = np.where(flipped, 1 - data["y"], data["y"]) + 0.01 * rng.normal(size=n)
    order = rng.permutation(n)
    return AuditState(data, "y", np.sort(order[:1100]), np.sort(order[1100:]))


def test_proxy_that_carries_most_of_the_skill_is_flagged():
    state = weak_features_with_proxy()
    result = TargetProxyDetector().scores(state)
    assert result["scores"]["proxy"] < 0.95
    assert "proxy" in result["flagged"]
    assert TargetProxyDetector(dominance=9.0).scores(state)["flagged"] == []


def test_clean_weak_data_flags_nothing():
    state = weak_features_with_proxy(with_proxy=False)
    assert TargetProxyDetector().scores(state)["flagged"] == []


def test_top_features_are_reported():
    result = TargetProxyDetector().scores(weak_features_with_proxy())
    assert list(result["top_features"])[0] == "proxy"
    assert len(result["top_features"]) == 3
