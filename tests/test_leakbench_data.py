"""LeakBench's public datasets, oracle and clean-base checks, on small stand-in files.

The real archives are not in the repository, so each test writes a tiny zip with the same layout and
column names as the UCI file and points LEAKBENCH_DATA at it.
"""
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import leakbench  # noqa: E402
from leakbench import checks, datasets, oracle, plant  # noqa: E402
from leakbench.datasets import ENTITY, TARGET, TIME  # noqa: E402


def _zip(path: Path, files: dict) -> None:
    with zipfile.ZipFile(path, "w") as z:
        for name, content in files.items():
            z.writestr(name, content)


def _csv(frame: pd.DataFrame, **kwargs) -> str:
    return frame.to_csv(index=False, **kwargs)


def _make_files(folder: Path) -> None:
    rng = np.random.default_rng(0)
    # parkinsons: 42 patients, 15 recordings each; total_UPDRS follows motor_UPDRS
    subject = np.repeat(np.arange(1, 43), 15)
    level = rng.normal(20, 6, 42)[subject - 1]
    park = pd.DataFrame({"subject#": subject, "age": 50 + subject, "test_time": np.tile(np.arange(15.0), 42),
                         "Jitter(%)": level / 100 + rng.normal(0, 0.01, len(subject)),
                         "Shimmer": rng.normal(size=len(subject))})
    park["motor_UPDRS"] = level + rng.normal(0, 1, len(subject))
    park["total_UPDRS"] = park["motor_UPDRS"] * 1.3 + rng.normal(0, 0.5, len(subject))
    _zip(folder / datasets.SOURCES["parkinsons"].file, {"parkinsons_updrs.data": _csv(park)})

    # har: a zip inside a zip, whitespace tables, plus a macOS "._" file to skip
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        for part, people in (("train", range(1, 21)), ("test", range(21, 31))):
            person = np.repeat(list(people), 20)
            activity = np.tile([1, 4, 5, 6], len(person) // 4)
            X = rng.normal(size=(len(person), 6)) + (activity == 5)[:, None]
            z.writestr(f"UCI HAR Dataset/{part}/X_{part}.txt", "\n".join(" ".join(f"{v:.4f}" for v in r) for r in X))
            z.writestr(f"UCI HAR Dataset/{part}/y_{part}.txt", "\n".join(map(str, activity)))
            z.writestr(f"UCI HAR Dataset/{part}/subject_{part}.txt", "\n".join(map(str, person)))
            z.writestr(f"__MACOSX/UCI HAR Dataset/{part}/._X_{part}.txt", "junk")
    _zip(folder / datasets.SOURCES["har"].file, {"UCI HAR Dataset.zip": inner.getvalue()})

    # bike: 30 days of hourly counts
    stamps = pd.date_range("2012-01-01", periods=720, freq="h")
    bike = pd.DataFrame({"instant": np.arange(1, 721), "dteday": stamps.strftime("%Y-%m-%d"), "season": 1, "yr": 1,
                         "mnth": stamps.month, "hr": stamps.hour, "weekday": stamps.day_of_week,
                         "temp": rng.uniform(size=720), "hum": rng.uniform(size=720)})
    bike["casual"] = rng.integers(0, 50, 720)
    bike["registered"] = (100 * bike["temp"] + 20 * (bike["hr"] > 7)).astype(int) + rng.integers(0, 10, 720)
    bike["cnt"] = bike["casual"] + bike["registered"]
    _zip(folder / datasets.SOURCES["bike"].file, {"hour.csv": _csv(bike), "day.csv": "x\n1\n"})

    # appliances: readings every 10 minutes for 25 days
    stamps = pd.date_range("2016-01-11 17:00", periods=3600, freq="10min")
    energy = pd.DataFrame({"date": stamps.strftime("%Y-%m-%d %H:%M:%S"), "Appliances": rng.integers(20, 400, 3600),
                           "T1": rng.normal(20, 2, 3600), "RH_1": rng.normal(40, 5, 3600)})
    energy["rv1"] = rng.uniform(0, 50, 3600)
    energy["rv2"] = energy["rv1"]
    _zip(folder / datasets.SOURCES["appliances"].file, {"energydata_complete.csv": _csv(energy)})

    # wine: red and white, with some exact repeats
    def wines(n):
        w = pd.DataFrame({"fixed acidity": rng.normal(7, 1, n).round(1), "alcohol": rng.normal(10, 1, n).round(1)})
        w["quality"] = np.clip((w["alcohol"] - 4).round(), 3, 9).astype(int)
        return pd.concat([w, w.iloc[:10]], ignore_index=True)
    _zip(folder / datasets.SOURCES["wine"].file, {"winequality-red.csv": _csv(wines(300), sep=";"),
                                                    "winequality-white.csv": _csv(wines(400), sep=";")})

    # abalone: no header, sex as text, rings as a whole number
    n = 800
    length = rng.uniform(0.1, 0.8, n)
    abalone = pd.DataFrame({"sex": rng.choice(["M", "F", "I"], n), "length": length.round(3),
                            "diameter": (0.8 * length).round(3), "height": (0.3 * length).round(3),
                            "whole": (2 * length ** 3).round(4), "shucked": (length ** 3).round(4),
                            "viscera": (0.5 * length ** 3).round(4), "shell": (0.6 * length ** 3).round(4),
                            "rings": (5 + 15 * length + rng.normal(0, 1, n)).round().astype(int)})
    _zip(folder / datasets.SOURCES["abalone"].file, {"abalone.data": abalone.to_csv(index=False, header=False)})


@pytest.fixture
def stand_in(tmp_path, monkeypatch):
    _make_files(tmp_path)
    monkeypatch.setenv("LEAKBENCH_DATA", str(tmp_path))
    monkeypatch.setattr(datasets, "VERIFY", False)
    datasets.dataset.cache_clear()
    oracle.twin_score.cache_clear()
    yield tmp_path
    datasets.dataset.cache_clear()
    oracle.twin_score.cache_clear()


def test_missing_file_says_where_to_get_it(tmp_path, monkeypatch):
    monkeypatch.setenv("LEAKBENCH_DATA", str(tmp_path))
    datasets.dataset.cache_clear()
    with pytest.raises(datasets.MissingData, match="archive.ics.uci.edu"):
        datasets.dataset("abalone")
    datasets.dataset.cache_clear()


def test_a_changed_file_is_refused(stand_in, monkeypatch):
    monkeypatch.setattr(datasets, "VERIFY", True)
    with pytest.raises(datasets.MissingData, match="SHA-256"):
        datasets.dataset("abalone")


def test_loaders_read_every_file(stand_in):
    park = datasets.dataset("parkinsons")
    assert park.kind == "entity" and "total_UPDRS" not in park.frame and ENTITY in park.frame
    assert "total_UPDRS" in datasets.dataset("parkinsons", natural=True).frame

    har = datasets.dataset("har")
    assert set(har.frame[TARGET]) == {0, 1} and har.frame[ENTITY].nunique() == 30
    assert len(har.frame) == 600 * 2 // 4          # only sitting (4) and standing (5) rows

    bike = datasets.dataset("bike")
    assert bike.kind == "time" and {"instant", "dteday", "casual", "registered"}.isdisjoint(bike.frame)
    assert bike.frame[TIME].iloc[1] - bike.frame[TIME].iloc[0] == pd.Timedelta(hours=1)
    natural = datasets.dataset("bike", natural=True).frame
    assert (natural["casual"] + natural["registered"] == natural[TARGET]).all()

    assert datasets.dataset("appliances").step == 6
    wine = datasets.dataset("wine")
    assert not wine.frame.duplicated().any() and wine.text == ("colour",)
    abalone = datasets.dataset("abalone")
    assert abalone.task == "regression" and abalone.frame["sex"].dtype != float
    with pytest.raises(ValueError, match="no natural proxy"):
        datasets.dataset("wine", natural=True)


def test_clean_bases_keep_entities_whole_and_time_in_order(stand_in):
    for name in ("parkinsons", "har"):
        built = plant.build(name, {}, seed=0)
        split = np.asarray(built.split)
        train, test = set(built.data.loc[split == "train", ENTITY]), set(built.data.loc[split == "test", ENTITY])
        assert train and test and not train & test
    for name in ("bike", "appliances"):
        built = plant.build(name, {}, seed=0)
        split = np.asarray(built.split)
        times = built.data[TIME]
        assert times[split == "train"].max() < times[split == "test"].min()
        assert times[split == "train"].max().normalize() < times[split == "test"].min().normalize()  # between days
    hourly = plant.build("appliances", {}, seed=0).data[TIME].diff().dropna()
    assert (hourly == pd.Timedelta(hours=1)).all()


@pytest.mark.parametrize("leaks", [{"hidden": "high"}, {"group": "high"}, {"temporal": "high"}, {"near": "high"}])
def test_leaks_are_planted_where_they_apply(stand_in, leaks):
    name = "bike" if "temporal" in leaks else "parkinsons"
    built = plant.build(name, leaks, seed=1)
    if "hidden" in leaks:
        assert built.group_col is None and ENTITY not in built.data
    if "near" in leaks:
        assert len(built.data) > len(plant.build(name, {}, seed=1).data)
    with pytest.raises(ValueError):
        plant.build("abalone", {"temporal": "high"}, seed=0)


def test_the_twin_is_the_clean_scenario(stand_in):
    row = leakbench.run_one("abalone", {}, seed=0, n_boot=20)
    assert row["true_inflation"] == pytest.approx(0.0, abs=1e-12)
    assert row["leaky"] == pytest.approx(oracle.twin_score("abalone", 0))


def test_group_leaks_average_the_truth_over_splits(stand_in):
    mean, n = oracle.true_score("parkinsons", {"group": "high"}, seed=0)
    draws = [oracle.twin_score("parkinsons", 0, draw=k) for k in range(oracle.TRUTH_SPLITS)]
    assert n == oracle.TRUTH_SPLITS and mean == pytest.approx(np.mean(draws))
    assert draws[0] == oracle.twin_score("parkinsons", 0) and len(set(draws)) > 1
    assert oracle.true_score("parkinsons", {"dup": "high"}, seed=0) == (draws[0], 1)
    assert not oracle.resplit("bike", {"temporal": "high"})


def test_oracle_matches_a_case_with_a_known_answer():
    # pure-noise features: the clean model is at chance (AUC 0.5); a copy of the target makes it perfect
    rng = np.random.default_rng(5)
    frame = pd.DataFrame(rng.normal(size=(600, 5)), columns=[f"x{i}" for i in range(5)])
    frame[TARGET] = rng.integers(0, 2, 600)
    split = ["train"] * 450 + ["test"] * 150
    clean = oracle.score(plant.Built(frame, split, "binary"), seed=0)
    leaky = oracle.score(plant.Built(frame.assign(proxy=frame[TARGET]), split, "binary"), seed=0)
    assert leaky == pytest.approx(1.0)
    assert leaky - clean == pytest.approx(0.5, abs=0.1)


def test_natural_variant_truth_counts_both_leaks(stand_in):
    row = leakbench.run_one("parkinsons", {}, seed=0, n_boot=20, natural=True)
    assert row["variant"] == "natural" and row["detected_natural"] == "total_UPDRS"
    assert row["true_inflation"] > 0.1            # the natural proxy alone inflates the score


def test_independent_checks_find_nothing_on_a_clean_base(stand_in):
    row = checks.check_base("parkinsons", 0)
    assert row["exact_duplicates"] == 0 and row["entities_in_both"] == 0
    row = checks.check_base("appliances", 0)
    assert row["time_ordered"] and row["identical_columns"] == 1          # rv1 = rv2
    table = checks.check_all(["abalone", "bike"], range(2))
    assert "| abalone |" in checks.summarise_checks(table)


def test_independent_checks_see_a_planted_copy(stand_in, monkeypatch):
    real_build = plant.build
    monkeypatch.setattr(checks, "build", lambda name, leaks, seed: real_build(name, {"dup": "high"}, seed))
    assert checks.check_base("abalone", 0)["exact_duplicates"] > 0
