"""ID leakage, missingness proxies and target encoding built before the split."""
import numpy as np
import pandas as pd
import pytest

from leakdeflator import (
    Audit,
    AuditState,
    IdLeakageDetector,
    MissingnessProxyDetector,
    TargetEncodingDetector,
    TargetProxyDetector,
)


def base(n=2400, seed=0, regression=False):
    """Six ordinary features, a target that two of them explain in part, and a random 75/25 split."""
    rng = np.random.default_rng(seed)
    data = pd.DataFrame(rng.normal(size=(n, 6)), columns=[f"f{i}" for i in range(6)])
    signal = 0.9 * data["f0"] - 0.6 * data["f1"] + rng.normal(size=n)
    data["y"] = signal if regression else (signal > 0.3).astype(int)
    split = np.where(rng.uniform(size=n) < 0.75, "train", "test")
    return data, split, rng


def state_of(data, split, **roles):
    return AuditState.from_split_labels(data, "y", split, **roles)


def emptied(data, rng, share_if_high, share_if_low):
    """A column of noise, emptied more often for one outcome than for the other."""
    high = data["y"] > data["y"].median() if data["y"].nunique() > 2 else data["y"] == 1
    empty = rng.uniform(size=len(data)) < np.where(high, share_if_high, share_if_low)
    return np.where(empty, np.nan, rng.normal(size=len(data)))


def sorted_ids(data, rng, noise=0.3):
    """Record numbers given out roughly in order of the outcome."""
    order = np.argsort(-data["y"].to_numpy(dtype=float) + rng.uniform(-noise, noise, len(data)), kind="stable")
    ids = np.empty(len(data), dtype=int)
    ids[order] = np.arange(len(data))
    return ids


def encode(data, split, rng, n_categories=400, rows="all", decimals=None):
    """Mean of the target per category, taken over all rows (the leak) or over training rows only."""
    category = pd.Series(rng.integers(0, n_categories, len(data)))
    train = split == "train"
    if rows == "all":
        values = data["y"].groupby(category).transform("mean")
    else:
        means = data.loc[train, "y"].groupby(category[train]).mean()
        values = category.map(means).fillna(data.loc[train, "y"].mean())
    values = values.to_numpy(dtype=float)
    return (np.round(values, decimals) if decimals is not None else values), category


# missingness proxy

def test_emptiness_that_follows_the_target_is_flagged():
    data, split, rng = base()
    data["lab"] = emptied(data, rng, 0.10, 0.92)
    finding = MissingnessProxyDetector().detect(state_of(data, split))
    assert finding.detected
    assert finding.details["flagged"] == ["lab"]
    assert "lab" in finding.message and "empty" in finding.message


def test_emptiness_at_random_is_not_flagged():
    data, split, rng = base()
    data["lab"] = emptied(data, rng, 0.40, 0.40)
    finding = MissingnessProxyDetector().detect(state_of(data, split))
    assert not finding.detected and finding.details["flagged"] == []


def test_a_column_with_few_empty_cells_is_not_checked():
    data, split, rng = base()
    data["lab"] = rng.normal(size=len(data))
    data.loc[data.index[:5], "lab"] = np.nan
    finding = MissingnessProxyDetector().detect(state_of(data, split))
    assert not finding.detected and "lab" not in finding.details["scores"]


def test_emptiness_tied_to_one_class_of_many_is_flagged():
    # A flag with two values cannot separate six classes, so the average over classes stays low.
    # One class against the rest is the question that matters.
    data, split, rng = base()
    data["y"] = rng.integers(0, 6, len(data))
    empty = rng.uniform(size=len(data)) < np.where(data["y"] == 3, 0.92, 0.10)
    data["lab"] = np.where(empty, np.nan, rng.normal(size=len(data)))
    data["other"] = np.where(rng.uniform(size=len(data)) < 0.4, np.nan, rng.normal(size=len(data)))
    finding = MissingnessProxyDetector().detect(state_of(data, split))
    assert finding.details["flagged"] == ["lab"]
    assert finding.details["scores"]["lab"] > 0.85 and finding.details["scores"]["other"] < 0.6
    assert "class 3" in finding.message


def test_emptiness_is_flagged_for_a_numeric_target():
    data, split, rng = base(regression=True)
    data["lab"] = emptied(data, rng, 0.05, 0.95)
    finding = MissingnessProxyDetector().detect(state_of(data, split))
    assert finding.details["flagged"] == ["lab"]


def test_missingness_fix_drops_only_confirmed_columns():
    data, split, rng = base()
    data["lab"] = emptied(data, rng, 0.10, 0.92)
    state = state_of(data, split)
    assert "lab" in MissingnessProxyDetector(confirmed=[]).fix(state).feature_columns
    assert "lab" not in MissingnessProxyDetector(confirmed=["lab"]).fix(state).feature_columns


# ID leakage

def test_record_numbers_sorted_by_outcome_are_flagged():
    data, split, rng = base()
    data["record_no"] = sorted_ids(data, rng)
    finding = IdLeakageDetector().detect(state_of(data, split))
    assert finding.detected and finding.details["flagged"] == ["record_no"]


def test_text_ids_with_a_case_control_prefix_are_flagged():
    data, split, rng = base()
    numbers = rng.permutation(len(data))
    data["sample"] = [("CASE" if y else "CTRL") + f"-{k:05d}" for y, k in zip(data["y"], numbers)]
    finding = IdLeakageDetector().detect(state_of(data, split))
    assert finding.details["flagged"] == ["sample"]


def test_random_record_numbers_are_not_flagged():
    data, split, rng = base()
    data["record_no"] = rng.permutation(len(data))
    finding = IdLeakageDetector().detect(state_of(data, split))
    assert not finding.detected
    assert "record_no" in finding.details["candidates"]


def test_measurements_are_not_taken_for_ids():
    data, split, rng = base()
    data["income"] = (20000 + 30000 * rng.lognormal(size=len(data)) + 9000 * data["y"]).astype(int)
    data["weight"] = 70 + 9 * data["f0"]
    finding = IdLeakageDetector().detect(state_of(data, split))
    assert finding.details["candidates"] == []
    assert not finding.detected


def test_the_marked_id_column_is_noted_but_is_not_a_leak_in_our_model():
    data, split, rng = base()
    data["record_no"] = sorted_ids(data, rng)
    finding = IdLeakageDetector().detect(state_of(data, split, id_col="record_no"))
    assert not finding.detected
    assert finding.details["marked_id"]["predicts_target"]
    assert "record_no" in finding.message


# target encoding

@pytest.mark.parametrize("decimals", [None, 4])
def test_encoding_built_with_all_rows_is_found(decimals):
    data, split, rng = base()
    data["city_rate"], _ = encode(data, split, rng, rows="all", decimals=decimals)
    finding = TargetEncodingDetector().detect(state_of(data, split))
    assert finding.detected and list(finding.details["columns"]) == ["city_rate"]
    assert finding.details["columns"]["city_rate"]["match_all_rows"] >= 0.95


def test_encoding_built_with_training_rows_passes():
    data, split, rng = base()
    data["city_rate"], _ = encode(data, split, rng, rows="train")
    finding = TargetEncodingDetector().detect(state_of(data, split))
    assert not finding.detected
    assert finding.details["built_correctly"] == ["city_rate"]


def test_encoding_of_a_numeric_target_is_found():
    data, split, rng = base(regression=True)
    data["city_mean"], _ = encode(data, split, rng, rows="all")
    finding = TargetEncodingDetector().detect(state_of(data, split))
    assert list(finding.details["columns"]) == ["city_mean"]


def test_a_copy_of_the_target_is_a_proxy_not_an_encoding():
    data, split, rng = base()
    data["copy"] = data["y"].astype(float)
    data["rounded"] = data["f0"].round(1)
    finding = TargetEncodingDetector().detect(state_of(data, split))
    assert not finding.detected and finding.details["built_correctly"] == []


def test_encoding_fix_uses_training_rows_only():
    data, split, rng = base()
    data["city_rate"], category = encode(data, split, rng, rows="all")
    data["city"] = "c" + category.astype(str)
    state = state_of(data, split)
    detector = TargetEncodingDetector()
    finding = detector.detect(state)
    assert finding.details["columns"]["city_rate"]["source"] == "city"
    fixed = detector.fix(state)

    train = split == "train"
    means = data.loc[train, "y"].groupby(category[train]).mean()
    prior = data.loc[train, "y"].mean()
    expected = category[~train].map(means).fillna(prior).to_numpy()
    np.testing.assert_allclose(fixed.data.loc[~train, "city_rate"].to_numpy(), expected, atol=1e-9)

    # a training row's value must not contain its own label: it differs from the plain training mean
    plain = category[train].map(means).to_numpy()
    assert np.mean(np.isclose(fixed.data.loc[train, "city_rate"].to_numpy(), plain)) < 0.5
    assert fixed.data["city_rate"].between(0, 1).all()
    assert state.data["city_rate"].equals(data["city_rate"])


def test_without_the_category_column_the_encoded_column_is_dropped():
    data, split, rng = base()
    data["city_rate"], _ = encode(data, split, rng, rows="all")
    state = state_of(data, split)
    detector = TargetEncodingDetector()
    finding = detector.detect(state)
    assert finding.details["columns"]["city_rate"]["source"] is None
    assert "drops the column" in finding.message
    assert "city_rate" not in detector.fix(state).feature_columns


# in an audit

def audit_of(data, split, **roles):
    audit = Audit.from_files(data, split=list(split), target="y", **roles)
    audit.detect()
    return audit


def test_each_column_belongs_to_one_detector():
    data, split, rng = base()
    data["lab"] = emptied(data, rng, 0.0, 1.0)
    data["record_no"] = sorted_ids(data, rng, noise=0.0)
    audit = audit_of(data, split)
    assert audit.findings["missingness_proxy"].details["flagged"] == ["lab"]
    assert audit.findings["id_leakage"].details["flagged"] == ["record_no"]
    assert audit.findings["target_proxy"].details["flagged"] == []


def test_confirmed_columns_go_to_the_detector_that_flagged_them():
    data, split, rng = base()
    data["lab"] = emptied(data, rng, 0.10, 0.92)
    data["record_no"] = sorted_ids(data, rng)
    audit = audit_of(data, split)
    audit.confirm_proxies(["lab", "record_no"])
    assert audit.detectors["missingness_proxy"].confirmed == ["lab"]
    assert audit.detectors["id_leakage"].confirmed == ["record_no"]
    assert audit.detectors["target_proxy"].confirmed == []
    assert audit.settings["confirmed_proxies"] == ["lab", "record_no"]


def test_new_fixes_join_the_shapley_game():
    data, split, rng = base()
    data["lab"] = emptied(data, rng, 0.10, 0.92)
    data["city_rate"], _ = encode(data, split, rng, rows="all", n_categories=800)
    audit = audit_of(data, split)
    audit.confirm_proxies(["lab"])
    result = audit.quantify(n_boot=0, n_repeats=0)
    assert set(result.shapley) == {"missingness_proxy", "target_encoding"}
    assert sum(result.shapley.values()) == pytest.approx(result.inflation, abs=1e-9)
    assert result.inflation > 0.05
    assert result.shapley["missingness_proxy"] > 0 and result.shapley["target_encoding"] > 0


def test_corrected_score_matches_the_data_without_the_leaks():
    data, split, rng = base()
    clean = audit_of(data, split)
    clean.confirm_proxies([])
    honest = clean.quantify(n_boot=0, n_repeats=0).leaky

    data["city_rate"], _ = encode(data, split, rng, rows="all", n_categories=800)
    audit = audit_of(data, split)
    result = audit.quantify(n_boot=0, n_repeats=0)
    assert result.leaky > honest + 0.05
    assert result.corrected == pytest.approx(honest, abs=0.02)


def test_an_audit_without_these_leaks_has_no_new_players():
    data, split, rng = base()
    data["record_no"] = rng.permutation(len(data))
    data["lab"] = emptied(data, rng, 0.40, 0.40)
    data["city_rate"], _ = encode(data, split, rng, rows="train")
    audit = audit_of(data, split)
    for name in ("id_leakage", "missingness_proxy", "target_encoding"):
        assert not audit.findings[name].detected
    audit.confirm_proxies([])
    assert audit.quantify(n_boot=0, n_repeats=0).shapley == {}


def test_encoding_fix_follows_a_group_resplit():
    data, split, rng = base()
    data["pid"] = rng.integers(0, 300, len(data))
    data["city_rate"], category = encode(data, split, rng, rows="all")
    data["city"] = "c" + category.astype(str)
    audit = audit_of(data, split, group_col="pid")
    assert audit.findings["group_leakage"].detected and audit.findings["target_encoding"].detected
    result = audit.quantify(n_boot=0, n_repeats=0)
    assert sum(result.shapley.values()) == pytest.approx(result.inflation, abs=1e-9)

    final = audit.corrected_state()
    train = np.zeros(len(data), dtype=bool)
    train[final.train_idx] = True
    means = data.loc[train, "y"].groupby(category[train]).mean()
    expected = category.iloc[final.test_idx].map(means).fillna(data.loc[train, "y"].mean()).to_numpy()
    np.testing.assert_allclose(final.data["city_rate"].to_numpy()[final.test_idx], expected, atol=1e-9)


# what calibration on LeakBench's development seeds showed

@pytest.mark.parametrize("kind", ["count", "last_year", "one_decimal", "risk_score"])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_feature_the_target_follows_is_not_an_encoding(kind, seed):
    # Group means match such a feature within its stored step, with or without the test rows.
    # Only a column that the test labels changed is an encoding built with them.
    rng = np.random.default_rng(seed)
    n = 1500
    data = pd.DataFrame(rng.normal(size=(n, 3)), columns=list("abc"))
    if kind == "count":
        data["f"] = rng.integers(0, 30, n)
        data["y"] = data["f"] + rng.normal(0, 1.5, n)
    elif kind == "last_year":
        data["f"] = rng.poisson(12, n)
        data["y"] = np.round(data["f"] + rng.normal(0, 2, n))
    elif kind == "one_decimal":
        data["f"] = np.round(rng.uniform(0, 5, n), 1)
        data["y"] = data["f"] + rng.normal(0, 0.3, n)
    else:
        data["f"] = rng.choice([0.1, 0.2, 0.3, 0.5, 0.7, 0.9], n)
        data["y"] = (rng.uniform(size=n) < data["f"]).astype(int)
    split = np.where(rng.uniform(size=n) < 0.75, "train", "test")
    finding = TargetEncodingDetector().detect(state_of(data, split))
    assert not finding.detected and finding.details["built_correctly"] == []


def test_an_encoding_with_few_distinct_values_is_found():
    # Categories of three to five rows and a rare outcome: the averages are 0, 1/5, 1/4, 1/3, 1/2 and little else.
    rng = np.random.default_rng(1)
    sizes = np.repeat([3, 4, 5], 50)
    category = pd.Series(rng.permutation(np.repeat(np.arange(len(sizes)), sizes)))
    n = len(category)
    data = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"))
    data["y"] = (rng.uniform(size=n) < 0.16).astype(int)
    split = np.where(rng.uniform(size=n) < 0.75, "train", "test")
    data["rate"] = data["y"].groupby(category).transform("mean")
    assert data["rate"].nunique() <= 11             # the first rule asked for ten groups besides 0 and 1
    finding = TargetEncodingDetector().detect(state_of(data, split))
    assert finding.details["flagged"] == ["rate"]


def test_an_encoding_is_not_read_as_repeated_measurements():
    # Rows of one category share the encoded value, which made them look like one entity measured twice.
    from leakdeflator import HiddenGroupDetector

    for rows in ("all", "train"):
        data, split, rng = base(n=600, seed=3)
        data["city_rate"], city = encode(data, split, rng, n_categories=200, rows=rows)
        data["city"] = "c" + city.astype(str)
        alone = HiddenGroupDetector().detect(state_of(data, split))
        assert alone.detected                      # the check on its own is fooled
        audit = Audit(state_of(data, split))
        findings = {f.leak_type: f for f in audit.detect()}
        assert not findings["hidden_groups"].detected
        assert findings["target_encoding"].detected == (rows == "all")


def test_one_large_group_cannot_carry_the_match():
    # A count that is 0 for most rows (an edge pixel) and a 0/1 target: the zeros "match" their
    # group mean within the whole-number step, and no other value does.
    rng = np.random.default_rng(2)
    n = 1500
    data = pd.DataFrame(rng.normal(size=(n, 3)), columns=list("abc"))
    data["pixel"] = np.where(rng.uniform(size=n) < 0.96, 0, rng.integers(1, 17, n))
    data["y"] = rng.integers(0, 10, n)
    split = np.where(rng.uniform(size=n) < 0.75, "train", "test")
    finding = TargetEncodingDetector().detect(state_of(data, split))
    assert not finding.detected and finding.details["built_correctly"] == []


# order of the fixes inside a coalition (review of WP7, 8 December 2026)

def test_a_column_is_rebuilt_from_the_training_rows_left_after_the_training_filters():
    """The oversampling fix removes synthetic training rows; a target encoding rebuilt in the same coalition must
    be learned from the rows that remain, not from the synthetic ones."""
    from leakdeflator.core.game import ORDER, Player, base_state

    data, split, _ = base()
    state0 = state_of(data, split)
    removed = state0.train_idx[:200]
    seen = {}

    def drop_synthetic(state):
        return state.with_split(np.setdiff1d(state.train_idx, removed), state.test_idx)

    def rebuild(state):
        seen["train"] = state.train_idx.copy()
        return state

    players = sorted([Player("oversampling", "train_filter", drop_synthetic),
                      Player("target_encoding", "feature_fix", rebuild)], key=lambda p: ORDER.index(p.name))
    final = base_state(state0, players)
    assert not np.isin(removed, seen["train"]).any()
    assert not np.isin(removed, final.train_idx).any()
