"""Raw scores for choosing the two tuned thresholds again (WP10b plan, W2): applied offline at the shipped
values, they must give exactly the detectors' own decisions, or nothing chosen from them can be trusted."""
import sys
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCH))

from leakbench import raw  # noqa: E402


@pytest.mark.parametrize("leaks", [{}, {"near": "high"}, {"proxy": "high"}, {"dup": "high", "proxy": "low"}])
def test_the_offline_rules_reproduce_the_detectors(leaks):
    row = raw.record("synthetic", leaks, seed=0)
    assert row["reproduced_near"] and row["reproduced_proxy"]


def test_a_planted_near_copy_is_found_at_the_shipped_bar_and_not_at_a_tiny_one():
    row = raw.record("synthetic", {"near": "high"}, seed=0)
    shipped = raw.label(row["near_shipped_bar"])
    assert row[f"near_found_{shipped}"] > 0
    assert row["near_found_0.025"] <= row[f"near_found_{shipped}"] <= row["near_found_0.2"]


def test_a_planted_proxy_is_found_and_the_grid_is_complete():
    row = raw.record("synthetic", {"proxy": "high"}, seed=0)
    assert row["proxy_found_0.5"]
    for value in raw.ALONE_GRID:
        assert f"proxy_found_{raw.label(value)}" in row and f"proxy_review_{raw.label(value)}" in row


def test_the_proxy_rule_only_moves_with_alone_min_for_numeric_targets():
    details = {"scores": {"a": 0.6, "b": 0.1}, "full": 0.6}
    assert raw.proxy_flagged(details, "regression", 0.5) == ["a"]
    assert raw.proxy_flagged(details, "regression", 0.7) == []
    assert raw.proxy_flagged(details, "regression", None) == []
    auc = {"scores": {"a": 0.8, "b": 0.55}, "full": 0.81}
    assert raw.proxy_flagged(auc, "classification", 0.3) == raw.proxy_flagged(auc, "classification", None)
