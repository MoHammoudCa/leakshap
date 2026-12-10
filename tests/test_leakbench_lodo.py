"""The leave-one-dataset-out rule (WP10b plan v1, W2 and decision P1), on small made-up tables."""
import sys
from pathlib import Path

import pandas as pd

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCH))

from leakbench import lodo  # noqa: E402
from leakbench.raw import ALONE_GRID, NEAR_GRID, label  # noqa: E402


def runs(dataset, config, planted_near, any_by_bar, task="classification", n_numeric=10, proxy=None):
    row = {"config": config, "dataset": dataset, "task": task, "n_numeric": n_numeric, "planted_near": planted_near,
           "planted_proxy": proxy is not None, "reproduced_near": True, "reproduced_proxy": True}
    for bar in NEAR_GRID:
        row[f"near_any_{label(bar)}"] = any_by_bar(bar)
    for a in ALONE_GRID:
        found, review = (proxy or (lambda _a: (False, 0)))(a)
        row[f"proxy_found_{label(a)}"], row[f"proxy_review_{label(a)}"] = found, review
    return row


def test_the_best_detection_wins_unless_it_flags_more_clean_runs():
    table = pd.DataFrame(
        [runs("a", "paper", True, lambda b: b >= 0.05)] * 4             # planted: found from 0.05 up
        + [runs("a", "paper", False, lambda b: b >= 0.15)] * 4)         # clean: flagged from 0.15 up
    value, detect, false = lodo.choose(table, NEAR_GRID, 0.10, lodo.near_rates)
    assert value == 0.10 and detect == 1.0 and false == 0.0               # 0.05-0.10 tie; closest to shipped


def test_a_higher_bar_is_taken_when_it_finds_more_without_more_false_flags():
    table = pd.DataFrame(
        [runs("a", "paper", True, lambda b: b >= 0.15)] * 4
        + [runs("a", "paper", False, lambda b: False)] * 4)
    assert lodo.choose(table, NEAR_GRID, 0.10, lodo.near_rates)[0] == 0.15


def test_each_fold_leaves_its_dataset_out_and_judges_it_on_the_judged_seeds():
    rows = []
    for d, found_from in (("a", 0.05), ("b", 0.05), ("c", 0.15)):
        for config in ("paper", "detection"):
            rows += [runs(d, config, True, lambda b, f=found_from: b >= f)] * 3
            rows += [runs(d, config, False, lambda b: b >= 0.2)] * 3
    table = lodo.folds(pd.DataFrame(rows))
    assert list(table["held_out"]) == ["a", "b", "c"]
    c = table.set_index("held_out").loc["c"]
    assert c["near_bar"] == 0.10 and c["near_detect"] == 0.0             # chosen on a and b, misses c's copies


def test_the_proxy_rule_is_chosen_on_numeric_targets_only():
    found = lambda a: (a is not None and a <= 0.6, 0)                     # noqa: E731
    rows = [runs("r", "paper", False, lambda b: False, task="regression", proxy=found)] * 3
    rows += [runs("r", "detection", False, lambda b: False, task="regression", proxy=found)] * 3
    rows += [runs("k", c, False, lambda b: False) for c in ("paper", "detection")]
    table = lodo.folds(pd.DataFrame(rows)).set_index("held_out")
    assert table.loc["k", "alone_min"].startswith("n/a")
    assert table.loc["r", "alone_min"] == "0.5"                           # chosen on no regression data: shipped
