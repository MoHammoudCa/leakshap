"""A proxy in regression when the honest model is weak.

The planted column does not reach the fixed bar, and the full model stays below the score that switches the
relative rules on, so today nothing is flagged. What gives the column away is that it alone predicts the target
far better than all the other features together.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_diabetes

from leakdeflator import AuditState, TargetProxyDetector

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))


def weak_regression(n=600, proxy_noise=0.6, with_proxy=True, groups=False, seed=0) -> AuditState:
    """Five features of which one helps a little; optionally a column equal to the target plus noise."""
    rng = np.random.default_rng(seed)
    data = pd.DataFrame(rng.normal(size=(n, 5)), columns=[f"f{i}" for i in range(5)])
    data["y"] = 0.4 * data["f0"] + rng.normal(size=n)
    if with_proxy:
        data["proxy"] = data["y"] + proxy_noise * data["y"].std() * rng.normal(size=n)
    if groups:
        data["person"] = rng.integers(0, 30, n)
    order = rng.permutation(n)
    return AuditState(data, "y", np.sort(order[:450]), np.sort(order[450:]), group_col="person" if groups else None)


def dominant_genuine_feature(n=600, seed=0) -> AuditState:
    """One honest feature explains two thirds of the target, the others the rest: strong, but not alone."""
    rng = np.random.default_rng(seed)
    data = pd.DataFrame(rng.normal(size=(n, 3)), columns=["area", "rooms", "age"])
    data["y"] = 2 * data["area"] + data["rooms"] + data["age"] + 0.3 * rng.normal(size=n)
    order = rng.permutation(n)
    return AuditState(data, "y", np.sort(order[:450]), np.sort(order[450:]))


@pytest.mark.parametrize("groups", [False, True])
def test_a_column_that_beats_all_the_others_together_is_flagged(groups):
    result = TargetProxyDetector().scores(weak_regression(groups=groups))
    assert result["scores"]["proxy"] < 0.90 and result["full"] < 0.80      # neither old rule can fire
    assert result["flagged"] == ["proxy"]
    alone, without = result["scores"]["proxy"], result["without"]["proxy"]
    assert alone >= 0.5 and without < 0.3 and alone - without >= 0.4


def test_the_old_rules_alone_miss_it():
    result = TargetProxyDetector(margin=None).scores(weak_regression())
    assert result["flagged"] == [] and result["without"] == {}


def test_the_finding_says_why():
    finding = TargetProxyDetector().detect(weak_regression())
    assert finding.detected and "proxy" in finding.message
    assert "better than all the other features together" in finding.message


def test_clean_weak_data_flags_nothing_and_costs_nothing():
    result = TargetProxyDetector().scores(weak_regression(with_proxy=False))
    assert result["flagged"] == [] and result["without"] == {}     # no feature is strong enough to be checked


def test_a_strong_honest_feature_among_useful_ones_is_left_alone():
    result = TargetProxyDetector().scores(dominant_genuine_feature())
    assert result["flagged"] == []
    assert 0 < result["scores"]["area"] - result["without"]["area"] < 0.4     # checked, and not far enough ahead


def test_the_diabetes_data_flags_nothing():
    frame = load_diabetes(as_frame=True).frame.rename(columns={"target": "y"})
    order = np.random.default_rng(0).permutation(len(frame))
    state = AuditState(frame, "y", np.sort(order[:330]), np.sort(order[330:]))
    assert TargetProxyDetector().scores(state)["flagged"] == []


def test_classification_is_not_touched():
    from test_proxy_dominance import weak_features_with_proxy

    result = TargetProxyDetector().scores(weak_features_with_proxy())
    assert result["without"] == {} and result["flagged"] == ["proxy"]
    assert TargetProxyDetector(margin=None).scores(weak_features_with_proxy())["flagged"] == ["proxy"]


def test_the_two_numbers_can_be_set():
    state = weak_regression()
    assert TargetProxyDetector(alone_min=0.95).scores(state)["flagged"] == []
    assert TargetProxyDetector(margin=0.99).scores(state)["flagged"] == []
    with pytest.raises(ValueError):
        TargetProxyDetector(margin=-0.1)


@pytest.mark.parametrize("seed", range(10))
def test_the_planted_proxy_on_parkinsons_is_found(seed):
    """Found in 1 of these 10 runs before the rule (development seeds; needs the UCI file)."""
    from leakbench.datasets import MissingData
    from leakbench.plant import TARGET, build

    from leakdeflator import Audit

    try:
        built = build("parkinsons", {"proxy": "high"}, seed)
    except MissingData:
        pytest.skip("the Parkinson's file is not on this machine")
    audit = Audit.from_files(built.data, split=built.split, target=TARGET, group_col=built.group_col, seed=seed,
                             task=built.task)
    proxy = {f.leak_type: f for f in audit.detect()}["target_proxy"]
    assert proxy.details["flagged"] == ["proxy"]
