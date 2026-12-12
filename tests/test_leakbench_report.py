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
    """Since the final run (E2) with the WP9 rules: 770 runs with every leak detected, 96.2% of their intervals hold
    the truth; 89.5% over all 880 (the run of 4 December, before WP9: 738, 93.5% and 84.0%)."""
    paper = pd.read_csv(PAPER)
    text = summarise(paper)
    assert "| Every planted leak detected | 770 | 0.002 | 96.2% | 89.2% |" in text
    rows = {line.split("|")[1].strip(): int(line.split("|")[2]) for line in text.splitlines()
            if line.startswith(("| Every planted leak detected", "| A planted leak missed",
                                "| All runs with a planted leak"))}
    assert rows["Every planted leak detected"] + rows["A planted leak missed"] == rows["All runs with a planted leak"]
    assert rows["All runs with a planted leak"] == 880
    assert "| All runs with a planted leak | 880 | 0.003 | 89.5% | 83.6% |" in text


# ---- measured before any rule changes: how many planted rows a check finds, and what a planted proxy scores

def test_the_benchmark_knows_which_rows_it_planted():
    from leakbench import plant

    clean = plant.build("synthetic", {}, 0)
    built = plant.build("synthetic", {"dup": "high", "near": "high", "smote": "high"}, 0)
    rows = built.planted_rows
    assert set(rows) == {"dup", "near", "smote"} and clean.planted_rows == {}
    assert len(rows["dup"]) > 0 and len(rows["near"]) > 0 and len(rows["smote"]) > 0
    assert not set(rows["dup"]) & set(rows["near"]) and not set(rows["near"]) & set(rows["smote"])
    split = pd.Series(built.split)
    assert (split[rows["dup"]] == "test").all() and (split[rows["near"]] == "test").all()
    assert max(max(part) for part in rows.values()) == len(built.data) - 1


def test_a_run_records_how_many_planted_copies_were_found():
    from leakbench.run import run_one

    row = run_one("synthetic", {"near": "high"}, 0, n_boot=0)
    assert row["rows_planted_near"] > 0
    assert row["rows_found_near"] == row["rows_planted_near"]          # near copies are found in full on this data
    assert row["rows_other_near"] == 0 and row["rows_planted_dup"] == 0
    clean = run_one("synthetic", {}, 0, n_boot=0)
    assert clean["rows_planted_near"] == 0 and clean["rows_found_near"] == 0


def test_a_run_records_what_the_planted_proxy_scores():
    from leakbench.run import run_one

    row = run_one("diabetes", {"proxy": "high"}, 0, n_boot=0)
    assert 0.5 < row["proxy_alone"] <= 1.0 and 0.5 < row["proxy_full"] <= 1.0
    assert row["proxy_without"] < row["proxy_alone"] - 0.2             # the other features cannot do what it does
    clean = run_one("diabetes", {}, 0, n_boot=0)
    assert pd.isna(clean["proxy_alone"]) and pd.isna(clean["proxy_without"])


def test_the_summary_shows_the_planted_rows_and_the_proxy_scores(runs):
    runs["rows_planted_near"] = [0, 0, 0, 0, 0, 0]
    runs["rows_found_near"] = 0
    runs["rows_other_near"] = 0
    runs.loc[1, ["planted_near", "detected_near", "rows_planted_near", "rows_found_near", "rows_other_near"]] = \
        ["high", True, 40, 10, 2]
    runs["proxy_alone"], runs["proxy_full"], runs["proxy_without"] = float("nan"), float("nan"), float("nan")
    runs.loc[2, ["proxy_alone", "proxy_full", "proxy_without"]] = [0.75, 0.70, -0.50]
    text = summarise(runs)
    assert "## Planted rows found" in text
    assert "| near_duplicates | toy | 1 | 25% | 2 |" in text
    assert "## The planted proxy: alone, with it, without it" in text
    assert "| toy | 1 | 0% (1) | 0.750 | 0.700 | -0.500 |" in text


def test_results_from_before_these_measurements_still_summarise():
    paper = pd.read_csv(PAPER)
    older = paper.drop(columns=[c for c in paper.columns if c.startswith(("rows_", "proxy_alone", "proxy_full",
                                                                          "proxy_without"))])
    text = summarise(older)              # a results file written before these columns existed
    assert "## Planted rows found" not in text and "## The planted proxy" not in text
