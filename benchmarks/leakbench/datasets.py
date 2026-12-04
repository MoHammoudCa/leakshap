"""LeakBench's datasets: loaders, their clean preparation, and the record of where each one comes from.

Four datasets ship with scikit-learn. Six come from the UCI Machine Learning Repository as zip files, which
are read from the data folder (`LEAKBENCH_DATA`, default `~/.cache/leakdeflator/leakbench`), checked
against their SHA-256 and never committed.

Every dataset is prepared as a *clean base* before anything is planted (WP4 plan, section 8a): known
leak sources of the data itself are removed, so the oracle's clean twin is free of them.
"""
from __future__ import annotations

import hashlib
import io
import os
import zipfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, make_classification

TARGET, ENTITY, TIME = "y", "entity", "time"
VERIFY = True  # tests switch this off to read small fixture files


@dataclass(frozen=True)
class Source:
    file: str
    sha256: str
    uci_id: int
    slug: str
    doi: str
    citation: str
    licence: str = "CC BY 4.0"

    @property
    def url(self) -> str:
        return f"https://archive.ics.uci.edu/dataset/{self.uci_id}/{self.slug}"


SOURCES = {
    "parkinsons": Source("parkinsons+telemonitoring.zip",
                         "2f82bb0ef96fa7d8d7edf4d97b89173e07c2cca7723440a64bc38918a83345df", 189,
                         "parkinsons+telemonitoring", "10.24432/C5ZS3N",
                         "Tsanas, A. & Little, M. (2009). Parkinsons Telemonitoring [Dataset]. UCI Machine Learning Repository."),
    "har": Source("human+activity+recognition+using+smartphones.zip",
                  "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031", 240,
                  "human+activity+recognition+using+smartphones", "10.24432/C54S4K",
                  "Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L. & Parra, X. (2013). Human Activity Recognition "
                  "Using Smartphones [Dataset]. UCI Machine Learning Repository."),
    "bike": Source("bike+sharing+dataset.zip", "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401",
                   275, "bike+sharing+dataset", "10.24432/C5W894",
                   "Fanaee-T, H. (2013). Bike Sharing [Dataset]. UCI Machine Learning Repository."),
    "appliances": Source("appliances+energy+prediction.zip",
                         "2fccf354445d886e7917620b0195db1f3e3e34d5a067a93b844694a4c561255a", 374,
                         "appliances+energy+prediction", "10.24432/C5VC8G",
                         "Candanedo, L. (2017). Appliances Energy Prediction [Dataset]. UCI Machine Learning Repository."),
    "wine": Source("wine+quality.zip", "3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4", 186,
                   "wine+quality", "10.24432/C56S3T",
                   "Cortez, P., Cerdeira, A., Almeida, F., Matos, T. & Reis, J. (2009). Wine Quality [Dataset]. "
                   "UCI Machine Learning Repository."),
    "abalone": Source("abalone.zip", "755a6a67c5b266961a3f149ea13be2cfb6e6c727e48cee3c83bc0b4526210ee4", 1,
                      "abalone", "10.24432/C55C7W",
                      "Nash, W., Sellers, T., Talbot, S., Cawthorn, A. & Ford, W. (1994). Abalone [Dataset]. "
                      "UCI Machine Learning Repository."),
}
BUILTIN = ["breast_cancer", "digits", "diabetes", "synthetic"]
NAMES = BUILTIN + list(SOURCES)


@dataclass(frozen=True)
class Dataset:
    """A clean base: features, the target `y`, and the entity or time column when the data has one."""

    name: str
    frame: pd.DataFrame
    task: str
    kind: str                     # "plain", "entity" or "time"
    entity: str | None = None
    time: str | None = None
    text: tuple[str, ...] = ()    # text (categorical) feature columns
    natural: tuple[str, ...] = ()  # natural proxy columns, present only in the natural-leak variant
    notes: tuple[str, ...] = field(default=())
    step: int = 1                 # time datasets: keep every `step`-th reading

    @property
    def features(self) -> list[str]:
        return [c for c in self.frame.columns if c not in (TARGET, self.entity, self.time)]


class MissingData(FileNotFoundError):
    pass


def data_dir() -> Path:
    return Path(os.environ.get("LEAKBENCH_DATA") or Path.home() / ".cache" / "leakdeflator" / "leakbench")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def archive(name: str) -> zipfile.ZipFile:
    """The dataset's zip file, checked against its recorded SHA-256."""
    source = SOURCES[name]
    path = data_dir() / source.file
    if not path.is_file():
        raise MissingData(f"LeakBench needs {source.file} in {data_dir()} (or the folder named by LEAKBENCH_DATA). "
                          f"Download it from {source.url} ({source.licence}).")
    if VERIFY and file_sha256(path) != source.sha256:
        raise MissingData(f"{path} is not the file LeakBench was built with (SHA-256 differs). "
                          f"Download it again from {source.url}.")
    return zipfile.ZipFile(path)


def available(name: str) -> bool:
    return name in BUILTIN or (data_dir() / SOURCES[name].file).is_file()


# ----------------------------------------------------------------------------- the four built-in datasets

def builtin(name: str) -> tuple[pd.DataFrame, pd.Series, str]:
    if name == "breast_cancer":
        X, y = load_breast_cancer(return_X_y=True, as_frame=True)
        return X, y, "binary"
    if name == "digits":
        X, y = load_digits(return_X_y=True, as_frame=True)
        return X.loc[:, X.std() > 0], (y >= 5).astype(int), "binary"
    if name == "diabetes":
        X, y = load_diabetes(return_X_y=True, as_frame=True)
        return X, y, "regression"
    X, y = make_classification(n_samples=1500, n_features=10, n_informative=5, weights=[0.85], random_state=0)
    return pd.DataFrame(X, columns=[f"f{i}" for i in range(10)]), pd.Series(y), "binary"


# ----------------------------------------------------------------------------- the six UCI datasets

def parkinsons(natural: bool) -> Dataset:
    frame = pd.read_csv(archive("parkinsons").open("parkinsons_updrs.data"))
    frame = frame.rename(columns={"subject#": ENTITY, "motor_UPDRS": TARGET})
    notes = ["patients kept whole: a patient's rows are never split", "test_time (days in the trial) is a feature"]
    if not natural:
        frame = frame.drop(columns=["total_UPDRS"])
        notes.append("total_UPDRS removed: it is a near copy of the target (natural proxy)")
    return Dataset("parkinsons", frame, "regression", "entity", entity=ENTITY,
                   natural=("total_UPDRS",) if natural else (), notes=tuple(notes))


def har(natural: bool) -> Dataset:
    outer = archive("har")
    inner = zipfile.ZipFile(io.BytesIO(outer.read("UCI HAR Dataset.zip")))
    names = {Path(n).name: n for n in inner.namelist() if not Path(n).name.startswith("._")}

    def table(file):
        return pd.read_csv(inner.open(names[file]), sep=r"\s+", header=None)

    parts = []
    for part in ("train", "test"):
        activity = table(f"y_{part}.txt")[0].to_numpy()
        X = table(f"X_{part}.txt")
        X.columns = [f"f{i:03d}" for i in range(X.shape[1])]
        labels = pd.DataFrame({ENTITY: table(f"subject_{part}.txt")[0].to_numpy(),
                               TARGET: (activity == 5).astype(int)})       # 4 sitting, 5 standing
        keep = (activity == 4) | (activity == 5)
        parts.append(pd.concat([X, labels], axis=1).loc[keep])
    frame = pd.concat(parts, ignore_index=True).copy()   # one block: 561 columns added one by one are slow
    return Dataset("har", frame, "binary", "entity", entity=ENTITY,
                   notes=("people kept whole", "target: standing vs sitting (the hardest pair of activities; "
                          "moving vs still is perfectly separable, which leaves leaks no room to inflate)",
                          "the person ID comes from subject_train.txt and subject_test.txt"))


def bike(natural: bool) -> Dataset:
    frame = pd.read_csv(archive("bike").open("hour.csv"))
    frame[TIME] = pd.to_datetime(frame["dteday"]) + pd.to_timedelta(frame["hr"], unit="h")
    frame = frame.rename(columns={"cnt": TARGET}).drop(columns=["instant", "dteday"])
    notes = ["instant (a row counter that encodes time order) removed", "time = date + hour"]
    if not natural:
        frame = frame.drop(columns=["casual", "registered"])
        notes.append("casual and registered removed: they add up to the target (natural proxies)")
    return Dataset("bike", frame, "regression", "time", time=TIME,
                   natural=("casual", "registered") if natural else (), notes=tuple(notes))


def appliances(natural: bool) -> Dataset:
    frame = pd.read_csv(archive("appliances").open("energydata_complete.csv"))
    frame[TIME] = pd.to_datetime(frame.pop("date"))
    frame = frame.rename(columns={"Appliances": TARGET})
    return Dataset("appliances", frame, "regression", "time", time=TIME, step=6,
                   notes=("readings every 10 minutes; every 6th is kept (hourly), so 500 rows cover about 3 weeks "
                          "like Bike Sharing (500 consecutive readings cover 3.5 days, too short to learn from)",
                          "rv1 and rv2 are identical random columns in the source"))


def wine(natural: bool) -> Dataset:
    zipped = archive("wine")
    red = pd.read_csv(zipped.open("winequality-red.csv"), sep=";").assign(colour="red")
    white = pd.read_csv(zipped.open("winequality-white.csv"), sep=";").assign(colour="white")
    frame = pd.concat([red, white], ignore_index=True)
    n_dup = int(frame.duplicated().sum())
    frame = frame.drop_duplicates().reset_index(drop=True)
    frame[TARGET] = (frame.pop("quality") >= 7).astype(int)
    return Dataset("wine", frame, "binary", "plain", text=("colour",),
                   notes=(f"{n_dup} duplicate rows removed from the clean base", "target: quality >= 7"))


def abalone(natural: bool) -> Dataset:
    columns = ["sex", "length", "diameter", "height", "whole_weight", "shucked_weight", "viscera_weight",
               "shell_weight", TARGET]
    frame = pd.read_csv(archive("abalone").open("abalone.data"), header=None, names=columns)
    return Dataset("abalone", frame, "regression", "plain", text=("sex",),
                   notes=("rounded measurements", "target: rings"))


LOADERS = {"parkinsons": parkinsons, "har": har, "bike": bike, "appliances": appliances, "wine": wine,
           "abalone": abalone}
NATURAL = {"parkinsons", "bike"}  # datasets with a natural proxy, for the interaction experiment


@lru_cache(maxsize=None)
def dataset(name: str, natural: bool = False) -> Dataset:
    """The clean base of a dataset (with its natural proxies kept when `natural`)."""
    if natural and name not in NATURAL:
        raise ValueError(f"{name} has no natural proxy")
    if name in BUILTIN:
        X, y, task = builtin(name)
        frame = X.copy()
        frame[TARGET] = y.to_numpy()
        return Dataset(name, frame, task, "plain")
    return LOADERS[name](natural)


def load(name: str) -> tuple[pd.DataFrame, pd.Series, str]:
    """Features, target and task of a dataset's clean base."""
    data = dataset(name)
    return data.frame[data.features], data.frame[TARGET], data.task
