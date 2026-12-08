"""Planting leaks of known strength in a dataset's clean base.

The clean base and its leak-free split are drawn first, from their own random stream, so a scenario
and its clean twin (the oracle, nothing planted) share the same base rows and the same base split:
the planted leak is the only difference between them.

| Leak | How it is planted | Datasets |
| --- | --- | --- |
| dup | training rows copied into the test set | all |
| near | training rows copied into the test set with noise of 1% of each numeric feature's spread | all |
| group | entity datasets: a random row split instead of the entity split; others: every row repeated with 5% jitter, then a random split | all |
| hidden | a random row split with the entity column removed | entity datasets |
| temporal | a random split instead of the time split | time datasets |
| proxy | a column equal to the target plus noise | all |
| smote | synthetic minority rows made before the split | classification |
| id | a record-number column handed out in the order of the outcome, with noise in the order | all |
| missing | a column of noise whose cells are empty mostly for one outcome | all |
| tenc | a random category and its average target, computed over all rows after everything else | all |

The last three have a "control" strength, a harmless look-alike that must not be flagged: record numbers
in random order, cells emptied at random, and the encoding computed from training rows only. They are
drawn from their own random streams, so adding one to a scenario leaves the other leaks exactly as they were.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from .datasets import ENTITY, TARGET, TIME, dataset

STRENGTH = {
    "dup": {"low": 0.10, "high": 0.40},
    "near": {"low": 0.10, "high": 0.40},
    "group": {"low": 3, "high": 8},
    "proxy": {"low": 1.5, "high": 0.4},
    "smote": {"low": 0.5, "high": 1.0},
    "hidden": {"high": 1},
    "temporal": {"high": 1},
    "id": {"low": 0.5, "high": 0.05, "control": None},  # noise added to the outcome's rank (0 to 1) before numbering
    "missing": {"low": (0.20, 0.80), "high": (0.10, 0.92), "control": (0.40, 0.40)},  # share empty: outcome group, rest
    "tenc": {"low": 10, "high": 3, "control": 3},       # rows per category: fewer rows, more of each row's own label
}
NEW_COLUMNS = {"id": "record", "missing": "lab", "tenc": "cat_rate"}
MIN_CATEGORIES = 12
NEAR_NOISE = 0.01
TEST_SHARE = 0.25
N_BASE = 500
ENTITY_COUNT = 40  # entity datasets: up to 40 entities (all of them when fewer), sharing N_BASE rows


@dataclass
class Built:
    data: pd.DataFrame
    split: list
    task: str
    group_col: str | None = None
    time_col: str | None = None
    proxies: list[str] = field(default_factory=list)  # planted and natural proxy columns present in the data
    columns: dict[str, str] = field(default_factory=dict)  # planted ID, emptiness or encoding column, by leak
    planted_rows: dict[str, list] = field(default_factory=dict)  # positions of planted copies and synthetic rows


def smote(X: np.ndarray, n_new: int, rng, k: int = 5) -> np.ndarray:
    neighbours = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)[1][:, 1:]
    base = rng.integers(0, len(X), n_new)
    partner = neighbours[base, rng.integers(0, k, n_new)]
    return X[base] + rng.uniform(size=(n_new, 1)) * (X[partner] - X[base])


def outcome_group(y: pd.Series, task: str) -> np.ndarray:
    """The rows a planted column is tied to: the upper half of a numeric target, or the class that sorts last."""
    if task == "regression":
        return (y > y.median()).to_numpy()
    return (y == sorted(pd.unique(y))[-1]).to_numpy()


def record_numbers(y: pd.Series, noise: float | None, rng) -> np.ndarray:
    """Record numbers 0..n-1 handed out in the order of the outcome (`noise` blurs the order; None: random)."""
    n = len(y)
    if noise is None:
        return rng.permutation(n)
    codes = y if pd.api.types.is_numeric_dtype(y) else pd.Series(pd.factorize(y, sort=True)[0])
    key = codes.rank(pct=True).to_numpy() + rng.normal(size=n) * noise
    numbers = np.empty(n, dtype=int)
    numbers[np.argsort(key, kind="stable")] = np.arange(n)
    return numbers


def target_encoding(frame: pd.DataFrame, split, task: str, training_rows_only: bool) -> np.ndarray:
    """The average target per category: over all rows (the leak), or over training rows only (the control)."""
    y = frame[TARGET]
    t = y.astype(float) if task == "regression" else pd.Series(outcome_group(y, task).astype(float), index=y.index)
    if not training_rows_only:
        return t.groupby(frame["cat"]).transform("mean").to_numpy()
    train = pd.Series(np.asarray(split) == "train", index=frame.index)
    means = t[train].groupby(frame.loc[train, "cat"]).mean()
    return frame["cat"].map(means).fillna(t[train].mean()).to_numpy()


def base(name: str, seed: int, natural: bool = False, n_base: int = N_BASE, draw: int = 0):
    """The clean base rows and their leak-free split: by entity, by time, or at random.

    `draw` > 0 keeps the same rows and draws another leak-free split of them (entity and plain
    datasets); the oracle averages over such draws for leaks that LeakDeflator fixes by re-splitting.
    """
    data = dataset(name, natural)
    frame = data.frame
    rng = np.random.default_rng([seed, 0])
    if data.kind == "entity":
        entities = rng.permutation(frame[ENTITY].unique())[:ENTITY_COUNT]
        per_entity = n_base // len(entities)
        rows = [frame.index[frame[ENTITY] == e].to_numpy() for e in entities]
        rows = np.concatenate([rng.permutation(r)[:per_entity] for r in rows])
        chosen = frame.loc[rows].reset_index(drop=True)
        n_test = max(1, round(TEST_SHARE * len(entities)))
        if draw:
            entities = np.random.default_rng([seed, 2, draw]).permutation(entities)
        test_entities = set(entities[:n_test])
        split = np.where(chosen[ENTITY].isin(test_entities), "test", "train")
    elif data.kind == "time":
        ordered = frame.sort_values(TIME).reset_index(drop=True)
        span = n_base * data.step
        start = rng.integers(0, len(ordered) - span + 1)
        chosen = ordered.iloc[start:start + span:data.step].reset_index(drop=True)
        cut = round((1 - TEST_SHARE) * len(chosen))
        days = chosen[TIME].dt.normalize()
        later = np.flatnonzero(days.to_numpy() > days.iloc[cut - 1])
        if len(later):
            cut = int(later[0])                   # the split falls between two days, never inside one
        split = np.where(np.arange(len(chosen)) < cut, "train", "test")
    else:
        keep = rng.choice(len(frame), size=min(n_base, len(frame)), replace=False)
        chosen = frame.iloc[keep].reset_index(drop=True)
        draws = rng.uniform(size=len(chosen))
        if draw:
            draws = np.random.default_rng([seed, 2, draw]).uniform(size=len(chosen))
        split = np.where(draws < 1 - TEST_SHARE, "train", "test")
    if data.kind == "plain" and not data.text:
        chosen = chosen.astype(float)
    return data, chosen, split


def numeric(data, frame: pd.DataFrame) -> list[str]:
    return [c for c in data.features if c in frame.columns and c not in data.text
            and pd.api.types.is_numeric_dtype(frame[c])]


def build(name: str, leaks: dict, seed: int, natural: bool = False, n_base: int = N_BASE,
          draw: int = 0, near_noise: float = NEAR_NOISE) -> Built:
    """The scenario's data and split, with the given leaks planted on the clean base.

    `near_noise` is the noise of the near copies as a share of each numeric feature's spread. The same
    rows are copied and pushed in the same directions whatever its value; only the distance changes.
    """
    data, frame, split = base(name, seed, natural, n_base, draw)
    rng = np.random.default_rng([seed, 1])
    group_col = data.entity
    time_col = data.time
    proxies = list(data.natural)
    planted_rows = {}
    unknown = set(leaks) - set(STRENGTH)
    if unknown:
        raise ValueError(f"unknown leaks: {sorted(unknown)}")
    if "hidden" in leaks and data.kind != "entity":
        raise ValueError("hidden groups are planted only on entity datasets")
    if "temporal" in leaks and data.kind != "time":
        raise ValueError("temporal leakage is planted only on time datasets")

    def random_split(n):
        return np.where(rng.uniform(size=n) < 1 - TEST_SHARE, "train", "test")

    if data.kind == "entity" and ("group" in leaks or "hidden" in leaks):
        split = random_split(len(frame))          # the same patients end up on both sides
        if "hidden" in leaks:
            frame = frame.drop(columns=[ENTITY])  # ... and nothing says which rows are one patient
            group_col = None
    elif "group" in leaks:
        repeats = STRENGTH["group"][leaks["group"]]
        cols = numeric(data, frame)
        noise = 0.05 * frame[cols].std().to_numpy()
        frame = frame.assign(**{ENTITY: np.arange(len(frame))})
        frame = frame.loc[frame.index.repeat(repeats)].reset_index(drop=True)
        frame[cols] = frame[cols] + rng.normal(size=(len(frame), len(cols))) * noise
        split = random_split(len(frame))
        group_col = ENTITY
    if "temporal" in leaks:
        split = random_split(len(frame))          # the future is used to predict the past

    if "smote" in leaks and data.task != "regression":
        cols = numeric(data, frame)
        counts = frame[TARGET].value_counts()
        minority = counts.idxmin()
        n_new = int((counts.max() - counts.min()) * STRENGTH["smote"][leaks["smote"]])
        parents = frame.loc[frame[TARGET] == minority]
        synthetic = smote(parents[cols].to_numpy(dtype=float), n_new, rng)
        extra = parents.iloc[rng.integers(0, len(parents), n_new)].reset_index(drop=True).copy()
        extra[cols] = synthetic                   # text columns are taken from a minority row
        if group_col:
            extra[group_col] = -1 - np.arange(n_new)
        planted_rows["smote"] = list(range(len(frame), len(frame) + n_new))
        frame = pd.concat([frame, extra], ignore_index=True)
        split = np.concatenate([split, random_split(n_new)])

    if "proxy" in leaks:
        spread = frame[TARGET].std()
        frame = frame.assign(proxy=frame[TARGET] + rng.normal(size=len(frame)) * spread
                             * STRENGTH["proxy"][leaks["proxy"]])
        proxies.append("proxy")

    columns = {leak: NEW_COLUMNS[leak] for leak in NEW_COLUMNS if leak in leaks}
    if "id" in leaks:                             # a copied record keeps its number, so these come before the copies
        frame = frame.assign(record=record_numbers(frame[TARGET], STRENGTH["id"][leaks["id"]],
                                                   np.random.default_rng([seed, 3])))
    if "missing" in leaks:
        own = np.random.default_rng([seed, 4])
        inside, outside = STRENGTH["missing"][leaks["missing"]]
        empty = own.uniform(size=len(frame)) < np.where(outcome_group(frame[TARGET], data.task), inside, outside)
        frame = frame.assign(lab=np.where(empty, np.nan, own.normal(size=len(frame))))
    if "tenc" in leaks:
        n_categories = max(MIN_CATEGORIES, len(frame) // STRENGTH["tenc"][leaks["tenc"]])
        codes = np.random.default_rng([seed, 5]).integers(0, n_categories, len(frame))
        frame = frame.assign(cat=[f"c{code}" for code in codes])

    for leak in ("dup", "near"):
        if leak not in leaks:
            continue
        train_rows = np.flatnonzero(split == "train")
        test_rows = np.flatnonzero(split == "test")
        n_copy = int(STRENGTH[leak][leaks[leak]] * len(test_rows))
        copies = frame.iloc[rng.choice(train_rows, size=n_copy, replace=False)].copy()
        if leak == "near":
            cols = numeric(data, copies)
            copies[cols] = copies[cols] + rng.normal(size=(n_copy, len(cols))) * near_noise * frame[cols].std().to_numpy()
        if group_col:
            copies[group_col] = -10_000 - np.arange(n_copy) - (n_copy if leak == "near" else 0)
        if time_col:                              # a copy is recorded in the test period
            copies[time_col] = frame[time_col].iloc[rng.choice(test_rows, size=n_copy)].to_numpy()
        planted_rows[leak] = list(range(len(frame), len(frame) + n_copy))
        frame = pd.concat([frame, copies], ignore_index=True)
        split = np.concatenate([split, ["test"] * n_copy])

    if "tenc" in leaks:                           # encoding is the last step, done on the file as it stands
        frame = frame.assign(cat_rate=target_encoding(frame, split, data.task, leaks["tenc"] == "control"))
    if group_col is None and ENTITY in frame.columns:
        frame = frame.drop(columns=[ENTITY])
    return Built(frame, list(split), data.task, group_col, time_col, proxies, columns, planted_rows)
