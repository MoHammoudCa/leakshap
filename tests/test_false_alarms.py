"""False alarms on clean cases (WP10b, W7): the cases are picked from the comparison table as intended."""
import sys
from pathlib import Path

import pandas as pd

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCH))

import false_alarms  # noqa: E402


def test_only_leakdeflator_alarms_on_clean_data_cases_are_picked():
    runs = pd.DataFrame([
        {"tool": "leakdeflator", "kind": "data", "planted": None, "any_alarm": True, "dataset": "a"},
        {"tool": "leakdeflator", "kind": "data", "planted": None, "any_alarm": False, "dataset": "b"},
        {"tool": "leakdeflator", "kind": "data", "planted": "dup", "any_alarm": True, "dataset": "c"},
        {"tool": "deepchecks", "kind": "data", "planted": None, "any_alarm": True, "dataset": "d"},
        {"tool": "leakdeflator", "kind": "code", "planted": None, "any_alarm": True, "dataset": "e"},
    ])
    assert list(false_alarms.clean_alarms(runs)["dataset"]) == ["a"]


def test_a_clean_case_is_audited_both_ways():
    plain = false_alarms.audit_case("synthetic", 0, drop_flagged=False, n_boot=0)
    worst = false_alarms.audit_case("synthetic", 0, drop_flagged=True, n_boot=0)
    assert plain["fired"] == worst["fired"]
    assert abs(plain["inflation"]) < 1e-9                    # nothing fired on clean synthetic data
