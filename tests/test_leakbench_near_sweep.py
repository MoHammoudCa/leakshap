"""LeakBench plants near copies at one noise level (1% of each feature's spread). One point cannot show where
the near-copy check stops finding them, so a sweep plants the same copies with more and with less noise and
counts, at each level, the planted rows found and the ordinary rows flagged."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

import leakbench  # noqa: E402
from leakbench import engine  # noqa: E402
from leakbench.plant import NEAR_NOISE, build  # noqa: E402
from leakbench.report import summarise  # noqa: E402
from leakbench.run import NEAR_NOISE_LEVELS, near_sweep  # noqa: E402


def quiet(*_):
    pass


def test_the_noise_can_be_set_and_only_the_noise_changes():
    usual = build("synthetic", {"near": "high"}, seed=0)
    same = build("synthetic", {"near": "high"}, seed=0, near_noise=NEAR_NOISE)
    louder = build("synthetic", {"near": "high"}, seed=0, near_noise=5 * NEAR_NOISE)
    pd.testing.assert_frame_equal(usual.data, same.data)
    assert louder.planted_rows == usual.planted_rows and list(louder.split) == list(usual.split)

    rows = usual.planted_rows["near"]
    features = [c for c in usual.data.columns if c != "y"]
    ordinary = usual.data.drop(index=rows)
    pd.testing.assert_frame_equal(louder.data.drop(index=rows), ordinary)        # nothing else moved
    # The same copies pushed five times as far: going back one quarter of the difference from the
    # usual copy lands on the row it was copied from, which is a training row.
    near, far = usual.data.loc[rows, features].to_numpy(), louder.data.loc[rows, features].to_numpy()
    source = near - (far - near) / 4
    train = ordinary[np.asarray(usual.split)[ordinary.index] == "train"][features].to_numpy()
    assert all((np.abs(train - row).max(axis=1) < 1e-9).any() for row in source)
    assert (usual.data.loc[rows, "y"] == louder.data.loc[rows, "y"]).all()         # a copy keeps its label


def test_the_levels_are_set_around_the_planted_noise():
    assert NEAR_NOISE in NEAR_NOISE_LEVELS and NEAR_NOISE_LEVELS == sorted(NEAR_NOISE_LEVELS)
    assert min(NEAR_NOISE_LEVELS) < NEAR_NOISE < max(NEAR_NOISE_LEVELS)


def test_a_sweep_counts_planted_rows_found_at_every_level():
    rows = pd.DataFrame(near_sweep("synthetic", range(2)))
    assert list(rows.columns) == ["dataset", "noise", "seed", "planted", "found", "other", "bar"]
    assert len(rows) == 2 * len(NEAR_NOISE_LEVELS) and set(rows["noise"]) == set(NEAR_NOISE_LEVELS)
    assert (rows["planted"] > 0).all() and (rows["found"] <= rows["planted"]).all()
    found = rows.groupby("noise")["found"].sum()
    assert found.is_monotonic_decreasing                      # more noise never finds more of the same copies
    assert found.iloc[0] == rows.groupby("noise")["planted"].sum().iloc[0]      # the least noisy copies are all found
    assert found.iloc[-1] < found.iloc[0]                     # and the sweep reaches the point where they are not
    usual = build("synthetic", {"near": "high"}, seed=0)      # the sweep leaves the usual scenario as it was
    pd.testing.assert_frame_equal(usual.data, build("synthetic", {"near": "high"}, seed=0, near_noise=NEAR_NOISE).data)


def test_the_summary_shows_the_sweep():
    sweep = pd.DataFrame([
        {"dataset": "toy", "noise": 0.01, "seed": 0, "planted": 40, "found": 40, "other": 0, "bar": 0.1},
        {"dataset": "toy", "noise": 0.01, "seed": 1, "planted": 40, "found": 38, "other": 0, "bar": 0.1},
        {"dataset": "toy", "noise": 0.05, "seed": 0, "planted": 40, "found": 10, "other": 1, "bar": 0.1},
        {"dataset": "toy", "noise": 0.05, "seed": 1, "planted": 40, "found": 0, "other": 0, "bar": 0.1},
    ])
    from test_leakbench_report import run                      # a runs table with one clean row
    text = summarise(pd.DataFrame([run("clean", True, 0.0)]), near_sweep=sweep)
    assert "## Near copies found as their noise grows" in text
    assert "| Dataset | 0.01 | 0.05 |" in text
    assert "| toy | 98% | 12% |" in text                       # 78 of 80 and 10 of 80, rows pooled over the seeds
    assert "1 ordinary row" in text


def test_a_run_writes_the_sweep_when_its_configuration_asks(tmp_path):
    engine.run_config("tiny", out=tmp_path, echo=quiet, overrides={"seeds": 1, "n_boot": 0, "near_sweep": True})
    sweep = pd.read_csv(tmp_path / "leakbench_near_sweep.csv")
    assert set(sweep["noise"]) == set(NEAR_NOISE_LEVELS) and set(sweep["dataset"]) == {"synthetic"}
    assert "## Near copies found as their noise grows" in (tmp_path / "leakbench_summary.md").read_text()


def test_the_paper_configuration_is_left_alone(tmp_path):
    assert not leakbench.CONFIGS["paper"].get("near_sweep")
    engine.run_config("tiny", out=tmp_path, echo=quiet, overrides={"seeds": 1, "n_boot": 0})
    assert not (tmp_path / "leakbench_near_sweep.csv").exists()


def test_the_judged_configuration_is_the_paper_run_on_seeds_nothing_was_set_on():
    """The near-copy bar and the regression proxy rule were set on seeds 0 to 9. They are judged on 200 to 209."""
    judged, paper = leakbench.CONFIGS["detection"], leakbench.CONFIGS["paper"]
    assert list(leakbench.configs.seeds(judged)) == list(range(200, 210))
    assert judged["near_sweep"]
    same = {k: v for k, v in judged.items() if k not in ("first_seed", "near_sweep")}
    assert same == paper                                       # the same datasets, scenarios and settings
    def first_seed_scenarios(config):
        first = leakbench.configs.seeds(config)[0]
        return [(dataset, leakbench.configs.scenario_name(leaks), natural)
                for dataset, leaks, seed, natural in leakbench.tasks(config | {"datasets": ["synthetic"]}) if seed == first]

    assert first_seed_scenarios(judged) == first_seed_scenarios(paper)
