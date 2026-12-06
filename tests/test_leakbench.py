"""LeakBench as a package (WP4 plan, steps 4.1 and 4.2).

The package must never write a quick run over the paper's results, must give the same numbers every time
for the same scenario and seed, and must give the same table whether a run is resumed, run in parallel or
run in one go. (That it gives exactly the numbers of the script it replaced was checked once, on Python
3.10 and 3.13, when it was written; saved numbers cannot be a permanent test, because scikit-learn's
results differ slightly between its versions. See WP4 plan v4, section 12.)
"""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCH))

import leakbench  # noqa: E402
from leakbench import engine  # noqa: E402

def quiet(*_):
    pass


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


@pytest.mark.parametrize("leaks, seed", [({"dup": "high"}, 0), ({"group": "high", "proxy": "high"}, 1),
                                         ({"dup": "high", "group": "high", "smote": "high"}, 0)])
def test_the_same_scenario_and_seed_give_the_same_numbers(leaks, seed):
    first = leakbench.run_one("synthetic", leaks, seed, n_boot=50)
    second = leakbench.run_one("synthetic", leaks, seed, n_boot=50)
    first.pop("seconds"), second.pop("seconds")
    assert pd.Series(first).equals(pd.Series(second))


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


# the ID, missingness and target-encoding leaks

from leakbench import plant  # noqa: E402


def target_group(y: pd.Series) -> pd.Series:
    return y == y.max()


@pytest.mark.parametrize("leak, column", [("id", "record"), ("missing", "lab"), ("tenc", "cat_rate")])
def test_a_new_leak_only_adds_its_columns(leak, column):
    clean = plant.build("synthetic", {"dup": "high", "proxy": "low"}, seed=1)
    built = plant.build("synthetic", {"dup": "high", "proxy": "low", leak: "high"}, seed=1)
    assert built.columns[leak] == column
    added = [c for c in built.data.columns if c not in clean.data.columns]
    assert added == (["cat", "cat_rate"] if leak == "tenc" else [column])
    assert built.data[clean.data.columns].equals(clean.data)     # the old leaks are planted exactly as before
    assert built.split == clean.split


def test_record_numbers_follow_the_outcome_or_not():
    high = plant.build("synthetic", {"id": "high"}, seed=0).data
    low = plant.build("synthetic", {"id": "low"}, seed=0).data
    control = plant.build("synthetic", {"id": "control"}, seed=0).data
    for data in (high, low, control):
        assert sorted(data["record"]) == list(range(len(data)))
    corr = [abs(data["record"].corr(data["y"])) for data in (high, low, control)]
    assert corr[0] > 0.8 > corr[1] > 0.3 and corr[2] < 0.15


def test_empty_cells_follow_the_outcome_or_not():
    def shares(level):
        data = plant.build("synthetic", {"missing": level}, seed=0).data
        empty = data["lab"].isna()
        group = target_group(data["y"])
        return empty[group].mean(), empty[~group].mean()

    inside, outside = shares("high")
    assert inside < 0.2 and outside > 0.8
    inside, outside = shares("low")
    assert 0.1 < inside < 0.35 and 0.65 < outside < 0.9
    inside, outside = shares("control")
    assert abs(inside - outside) < 0.12


def test_the_encoding_uses_all_rows_and_the_control_training_rows_only():
    built = plant.build("synthetic", {"tenc": "high", "dup": "high"}, seed=0)
    data, train = built.data, pd.Series(built.split) == "train"
    positive = target_group(data["y"]).astype(float)
    assert (data["cat_rate"] - positive.groupby(data["cat"]).transform("mean")).abs().max() < 1e-12
    assert data["cat"].nunique() > 100                           # about three rows per category

    control = plant.build("synthetic", {"tenc": "control"}, seed=0)
    data, train = control.data, pd.Series(control.split) == "train"
    positive = target_group(data["y"]).astype(float)
    means = positive[train].groupby(data.loc[train, "cat"]).mean()
    expected = data["cat"].map(means).fillna(positive[train].mean())
    assert (data["cat_rate"] - expected).abs().max() < 1e-12


@pytest.mark.parametrize("leak", ["id", "missing", "tenc"])
def test_new_leaks_are_found_and_measured(leak):
    row = leakbench.run_one("synthetic", {leak: "high"}, seed=0, n_boot=0)
    assert row[f"planted_{leak}"] == "high" and row[f"detected_{leak}"]
    assert row[f"shapley_{leak}"] == pytest.approx(row["inflation"])
    assert row["inflation"] > 0.02
    assert abs(row["recovery_error"]) < 0.05
    assert row["efficiency_gap"] < 1e-9


@pytest.mark.parametrize("leak", ["id", "missing", "tenc"])
def test_new_leak_controls_are_not_flagged(leak):
    row = leakbench.run_one("synthetic", {leak: "control"}, seed=0, n_boot=0)
    assert row[f"planted_{leak}"] == "control"
    assert not row[f"detected_{leak}"] and row[f"other_flags_{leak}"] == 0
    assert row["inflation"] == 0


def test_clean_data_has_no_new_leak_flagged():
    row = leakbench.run_one("synthetic", {}, seed=0, n_boot=0)
    for short in leakbench.NEW_LEAK_NAMES:
        assert row[f"planted_{short}"] == "" and not row[f"detected_{short}"] and row[f"other_flags_{short}"] == 0


def test_new_leak_configurations_leave_the_paper_run_alone():
    paper = leakbench.tasks(leakbench.CONFIGS["paper"] | {"datasets": ["synthetic"]})
    assert not any(set(leaks) & set(leakbench.NEW_LEAK_NAMES) for _, leaks, _, _ in paper)
    quick = leakbench.tasks(leakbench.CONFIGS["new_leaks_quick"])
    assert {seed for _, _, seed, _ in quick} == {0, 1}
    judged = leakbench.tasks(leakbench.CONFIGS["new_leaks"] | {"datasets": ["synthetic"]})
    assert min(seed for _, _, seed, _ in judged) == 100          # judged on seeds the rules were not set on
    scenarios = {leakbench.configs.scenario_name(leaks) for _, leaks, _, _ in quick}
    assert {"clean", "id:high", "id:control", "missing:low", "tenc:high", "id:high+missing:high+tenc:high"} <= scenarios


def test_a_new_leak_run_writes_its_tables(tmp_path):
    runs = engine.run_config("new_leaks_quick", out=tmp_path, echo=quiet,
                             overrides={"seeds": 1, "n_boot": 0, "scenarios": [{}, {"id": "high"}, {"id": "control"}]})
    assert list(runs["scenario"]) == ["clean", "id:high", "id:control"]
    summary = (tmp_path / "leakbench_summary.md").read_text()
    assert "| id_leakage | 100% (1 runs)" in summary
    assert "## Controls" in summary and "| id_leakage | 0% (1 runs) |" in summary
    sweep = pd.read_csv(tmp_path / "leakbench_new_leak_sweep.csv")
    assert set(sweep["leak"]) == {"id", "missing", "tenc"}
