"""The LeakBench summary keeps two things apart: how well a leak that was found is measured, and how often a
leak is missed. A missed leak cannot be measured, so pooling the two hides both."""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

from leakbench.report import every_leak_found, summarise  # noqa: E402
from leakbench.run import LEAK_NAMES, NEW_LEAK_NAMES  # noqa: E402

PAPER = ROOT / "benchmarks" / "results" / "paper" / "leakbench_runs.csv"


def run(scenario: str, covered: bool, error: float, **columns) -> dict:
    """One row of a runs table: nothing planted and nothing detected unless said."""
    row = {"dataset": "toy", "task": "binary", "variant": "clean", "scenario": scenario, "seed": 0,
           "leaky": 0.9, "corrected": 0.8, "inflation": 0.1, "true_inflation": 0.1 - error,
           "recovery_error": error, "covered": covered, "covered_single_split": covered, "ci_method": "bca",
           "efficiency_gap": 0.0, "order_spread": 0.0, "seconds": 1.0, "model_fits": 2, "review_flags": 0,
           "detected_natural": ""}
    for short in [*LEAK_NAMES, *NEW_LEAK_NAMES]:
        row.update({f"planted_{short}": "", f"detected_{short}": False, f"shapley_{short}": 0.0})
    for short in NEW_LEAK_NAMES:
        row.update({f"caught_by_{short}": "", f"other_flags_{short}": 0})
    row.update(columns)
    return row


@pytest.fixture
def runs() -> pd.DataFrame:
    return pd.DataFrame([
        run("clean", True, 0.0),
        run("dup:high", True, 0.002, planted_dup="high", detected_dup=True),
        run("proxy:high", False, 0.200, planted_proxy="high"),                                    # missed
        run("dup:high+proxy:high", False, 0.100, planted_dup="high", detected_dup=True, planted_proxy="high"),
        run("id:high", True, 0.004, planted_id="high", caught_by_id="target_proxy"),              # caught elsewhere
        run("id:control", True, 0.0, planted_id="control"),                                       # nothing to find
    ])


def test_a_run_counts_as_found_only_when_every_planted_leak_was_flagged(runs):
    assert every_leak_found(runs).tolist() == [True, True, False, False, True, True]


def test_a_column_another_check_caught_counts_as_found(runs):
    """The column is dropped and the score measured again, whichever check asked about it."""
    assert every_leak_found(runs)[4]
    runs.loc[4, "caught_by_id"] = ""
    assert not every_leak_found(runs)[4]


def test_the_summary_keeps_found_and_missed_apart(runs):
    text = summarise(runs)
    assert "## Recovery, found and missed apart" in text
    assert "| Every planted leak detected | 2 | 0.003 | 100.0% | 100.0% |" in text
    assert "| A planted leak missed | 2 | 0.150 | 0.0% | 0.0% |" in text
    assert "| All runs with a planted leak | 4 | 0.052 | 50.0% | 50.0% |" in text      # no clean run, no control


def test_older_results_without_the_new_checks_still_summarise(runs):
    old = runs.iloc[:4].drop(columns=[c for c in runs.columns if c.split("_")[-1] in NEW_LEAK_NAMES])
    text = summarise(old)
    assert "| Every planted leak detected | 1 | 0.002 | 100.0% | 100.0% |" in text
    assert "| A planted leak missed | 2 |" in text


def test_the_paper_run_gives_the_numbers_of_the_status_report():
    """738 runs with every leak detected, 93.5% of their intervals hold the truth; 84% over all 880."""
    paper = pd.read_csv(PAPER)
    text = summarise(paper)
    assert "| Every planted leak detected | 738 | 0.002 | 93.5% | 86.6% |" in text          # as in the paper table
    rows = {line.split("|")[1].strip(): int(line.split("|")[2]) for line in text.splitlines()
            if line.startswith(("| Every planted leak detected", "| A planted leak missed",
                                "| All runs with a planted leak"))}
    assert rows["Every planted leak detected"] + rows["A planted leak missed"] == rows["All runs with a planted leak"]
    assert rows["All runs with a planted leak"] == 880
    assert "| All runs with a planted leak | 880 | 0.005 | 84.0% | 78.3% |" in text
