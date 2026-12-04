"""LeakBench as a package (WP4 plan, steps 4.1 and 4.2).

The package must give exactly the numbers of the script it replaced, never write a quick run over the
paper's results, and give the same table whether a run is resumed, run in parallel or run in one go.
"""
import json
import math
import sys
from pathlib import Path

import pandas as pd
import pytest

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCH))

import leakbench  # noqa: E402
from leakbench import engine  # noqa: E402

# Rows of the quick run of benchmarks/leakbench.py on 4 December 2026, before it became a package.
REFERENCE = Path(__file__).parent / "data" / "leakbench_quick_reference.csv"


def quiet(*_):
    pass


def same(a, b) -> bool:
    missing = [v is None or v == "" or (isinstance(v, float) and math.isnan(v)) for v in (a, b)]
    if any(missing):
        return all(missing)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return a == pytest.approx(b, rel=1e-12, abs=1e-12)
    return str(a) == str(b)


def numbers(table: pd.DataFrame) -> pd.DataFrame:
    return table.drop(columns="seconds").reset_index(drop=True)


def test_planted_duplicates_are_found_and_measured():
    row = leakbench.run_one("synthetic", {"dup": "high"}, seed=0, n_boot=50)
    assert row["detected_dup"]
    assert row["inflation"] > 0
    assert row["efficiency_gap"] < 1e-9


def test_clean_data_has_no_planted_leak_flagged():
    row = leakbench.run_one("synthetic", {}, seed=0, n_boot=50)
    assert not any(row[f"detected_{short}"] for short in leakbench.LEAK_NAMES)


@pytest.mark.parametrize("scenario, seed", [("dup:high", 0), ("group:high+proxy:high", 1),
                                            ("dup:high+group:high+smote:high", 0)])
def test_the_package_gives_the_numbers_of_the_old_script(scenario, seed):
    reference = pd.read_csv(REFERENCE, keep_default_na=False, na_values=[""])
    expected = reference[(reference.scenario == scenario) & (reference.seed == seed)].iloc[0]
    leaks = dict(part.split(":") for part in scenario.split("+"))
    row = leakbench.run_one("synthetic", leaks, seed, n_boot=200)
    different = [c for c in reference.columns if not same(row.get(c), expected[c])]
    assert different == []


def test_a_quick_run_never_writes_over_the_paper_results():
    assert engine.default_out("paper") == BENCH / "results" / "paper"
    for name in leakbench.CONFIGS:
        if name != "paper":
            assert engine.default_out(name) != engine.default_out("paper")


def test_a_resumed_run_gives_the_table_of_an_uninterrupted_one(tmp_path):
    whole = engine.run_config("tiny", out=tmp_path / "whole", echo=quiet)
    stopped = engine.run_config("tiny", out=tmp_path / "resumed", max_tasks=1, echo=quiet)
    assert stopped is None
    assert len((tmp_path / "resumed" / engine.PARTIAL).read_text().splitlines()) == 1
    resumed = engine.run_config("tiny", out=tmp_path / "resumed", resume=True, echo=quiet)
    assert numbers(resumed).equals(numbers(whole))
    assert not (tmp_path / "resumed" / engine.PARTIAL).exists()
    env = json.loads((tmp_path / "resumed" / "environment.json").read_text())
    assert env["resumed_with"] == 1


def test_a_parallel_run_gives_the_same_numbers(tmp_path):
    single = engine.run_config("tiny", out=tmp_path / "one", echo=quiet)
    parallel = engine.run_config("tiny", out=tmp_path / "two", jobs=2, echo=quiet)
    assert numbers(parallel).equals(numbers(single))


def test_the_environment_of_a_run_is_recorded(tmp_path):
    engine.run_config("tiny", out=tmp_path, echo=quiet)
    env = json.loads((tmp_path / "environment.json").read_text())
    assert env["config_name"] == "tiny" and env["config"]["n_boot"] == 20
    assert set(env["packages"]) >= {"leakdeflator", "numpy", "pandas", "scikit-learn", "scipy"}
    assert len(env["datasets_sha256"]["synthetic"]) == 64
    assert env["started"] <= env["finished"]
    assert {"commit", "uncommitted_changes"} <= set(env["git"])
    for name in ("leakbench_runs.csv", "leakbench_summary.md"):
        assert (tmp_path / name).exists()
