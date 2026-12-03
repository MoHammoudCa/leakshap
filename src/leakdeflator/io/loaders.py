from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from leakdeflator.core.errors import InputError
from leakdeflator.core.evaluate import PredictionSet
from leakdeflator.core.state import AuditState

MIN_TEST_ROWS = 30
TRAIN_LABELS = ["train", "training"]
TEST_LABELS = ["test", "testing", "holdout"]


def read_table(path) -> pd.DataFrame:
    """Read a CSV, TSV, TXT, Excel or Parquet file."""
    path = Path(path)
    if not path.exists():
        raise InputError(f"File not found: {path}")
    suffix = path.suffix.lower()
    try:
        if suffix in (".csv", ".tsv", ".txt", ".data", ".dat"):
            frame = pd.read_csv(path, sep=None, engine="python")
        elif suffix in (".xlsx", ".xls"):
            frame = pd.read_excel(path)
        elif suffix == ".parquet":
            frame = pd.read_parquet(path)
        else:
            raise InputError(f"Unsupported file type '{suffix}'. Use CSV, TSV, Excel or Parquet.")
    except ImportError as exc:
        raise InputError(f"Reading {suffix} files needs an extra package: pip install \"leakdeflator[io]\".") from exc
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise InputError(f"Could not read {path.name}: {exc}") from exc
    if frame.empty:
        raise InputError(f"{path.name} contains no rows.")
    frame.columns = [str(c).strip() for c in frame.columns]
    return frame


def get_column(frame: pd.DataFrame, name: str, file_label: str) -> pd.Series:
    """Find a column by name, ignoring upper/lower case."""
    for col in frame.columns:
        if col.lower() == name.lower():
            return frame[col]
    raise InputError(f"The {file_label} needs a '{name}' column. Found: {', '.join(frame.columns)}.")


def file_sha256(path) -> str:
    """SHA-256 fingerprint of a file, read in blocks."""
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def row_positions(row_ids: pd.Series, data: pd.DataFrame, id_col, file_label: str) -> np.ndarray:
    """Match row_id values to row positions, using the ID column or row numbers."""
    if id_col is not None:
        ids = pd.Index(data[id_col].astype(str))
        if ids.has_duplicates:
            raise InputError(f"The ID column '{id_col}' has repeated values, so rows cannot be matched.")
        positions = ids.get_indexer(row_ids.astype(str))
    else:
        numbers = pd.to_numeric(row_ids, errors="coerce")
        if numbers.isna().any() or (numbers % 1 != 0).any():
            raise InputError(f"Without an ID column, '{file_label}' row_id values must be row numbers (0, 1, 2, ...).")
        positions = numbers.astype(int).to_numpy()
        positions = np.where((positions >= 0) & (positions < len(data)), positions, -1)
    n_missing = int((positions < 0).sum())
    if n_missing:
        raise InputError(f"{n_missing} row_id values in the {file_label} do not match any row of the data.")
    return np.asarray(positions)


def parse_split(data: pd.DataFrame, split, id_col=None) -> tuple[np.ndarray, np.ndarray]:
    """Turn a split into train and test row positions.

    `split` can be a column name in `data`, a split file or table with `row_id` and
    `split` columns, or a list with one label per row.
    """
    if isinstance(split, str) and split in data.columns:
        labels = data[split]
        positions = np.arange(len(data))
    elif isinstance(split, (str, Path)) and Path(split).suffix:
        table = read_table(split)
        labels = get_column(table, "split", "split file")
        positions = row_positions(get_column(table, "row_id", "split file"), data, id_col, "split file")
    elif isinstance(split, pd.DataFrame):
        labels = get_column(split, "split", "split table")
        positions = row_positions(get_column(split, "row_id", "split table"), data, id_col, "split table")
    else:
        labels = list(split)
        if len(labels) != len(data):
            raise InputError("The split labels must have one entry per data row.")
        positions = np.arange(len(data))

    labels = pd.Series(labels).astype(str).str.strip().str.lower().to_numpy()
    if len(np.unique(positions)) != len(positions):
        raise InputError("The split lists some rows more than once.")
    train = positions[np.isin(labels, TRAIN_LABELS)]
    test = positions[np.isin(labels, TEST_LABELS)]
    if len(train) == 0:
        raise InputError("The split has no training rows (label them 'train').")
    if len(test) == 0:
        raise InputError("The split has no test rows (label them 'test').")
    return np.sort(train), np.sort(test)


@dataclass
class LoadedData:
    """A ready-to-audit state plus warnings for the user."""

    state: AuditState
    warnings: list = field(default_factory=list)


def load_data(data, split, target, group_col=None, time_col=None, id_col=None, seed: int = 42) -> LoadedData:
    """Load and check the data and split, and build the starting AuditState."""
    if isinstance(data, (str, Path)):
        frame = read_table(data)
    else:
        frame = data.copy()
    frame = frame.reset_index(drop=True)

    for role, name in (("target", target), ("group", group_col), ("time", time_col), ("ID", id_col)):
        if name is not None and name not in frame.columns:
            raise InputError(f"The {role} column '{name}' is not in the data. Columns: {', '.join(frame.columns)}.")

    train, test = parse_split(frame, split, id_col)

    warnings = []
    missing = frame[target].isna().to_numpy()
    n_missing = int(missing[train].sum() + missing[test].sum())
    if n_missing:
        share = n_missing / (len(train) + len(test))
        message = f"{n_missing} rows ({share:.1%}) have no target value and were left out."
        if share > 0.2:
            message += " That is more than 20% of the rows; check the target column."
        warnings.append(message)
        train = train[~missing[train]]
        test = test[~missing[test]]

    if frame[target].iloc[np.concatenate([train, test])].nunique() < 2:
        raise InputError("The target has a single value in the audited rows, so there is nothing to predict.")
    if len(test) < MIN_TEST_ROWS:
        raise InputError(f"Only {len(test)} test rows remain; at least {MIN_TEST_ROWS} are needed for a stable audit.")

    if isinstance(split, str) and split in frame.columns:
        frame = frame.drop(columns=[split])

    state = AuditState(frame, target, train, test, seed=seed, group_col=group_col, time_col=time_col, id_col=id_col)
    return LoadedData(state, warnings)


def load_predictions(predictions, state: AuditState, task: str, positive_label=None) -> PredictionSet:
    """Read a predictions file with `row_id`, `prediction` and optional `score` columns.

    For binary tasks, `score` is the probability of `positive_label` (by default the
    class that sorts last, such as 1 or "yes"). Every test row needs a prediction.
    """
    if isinstance(predictions, (str, Path)):
        frame = read_table(predictions)
    else:
        frame = predictions
    positions = row_positions(get_column(frame, "row_id", "predictions file"), state.data, state.id_col,
                              "predictions file")
    labels = get_column(frame, "prediction", "predictions file").to_numpy()
    has_score = any(col.lower() == "score" for col in frame.columns)
    score = get_column(frame, "score", "predictions file").to_numpy(dtype=float) if has_score else None

    if len(np.unique(positions)) != len(positions):
        raise InputError("The predictions file lists some rows more than once.")
    n_missing = len(np.setdiff1d(state.test_idx, positions))
    if n_missing:
        raise InputError(f"{n_missing} test rows have no prediction in the predictions file.")

    where = pd.Series(np.arange(len(positions)), index=positions)
    order = where.loc[state.test_idx].to_numpy()
    y_true = state.data[state.target].to_numpy()[state.test_idx]

    if task == "regression":
        return PredictionSet(rows=state.test_idx, y_true=y_true, values=labels[order].astype(float))

    classes = np.array(sorted(pd.unique(state.data[state.target].dropna()), key=str))
    labels = labels[order]
    if y_true.dtype.kind in "iuf":
        labels = pd.to_numeric(pd.Series(labels), errors="coerce").to_numpy()

    if task == "binary" and score is not None:
        positive = positive_label if positive_label is not None else classes[-1]
        if positive not in classes.tolist():
            raise InputError(f"The positive label '{positive}' is not one of the target values {list(classes)}.")
        negative = classes[0] if classes[1] == positive else classes[1]
        s = score[order]
        if np.nanmin(s) < 0 or np.nanmax(s) > 1:
            raise InputError("The 'score' column must hold probabilities between 0 and 1.")
        return PredictionSet(rows=state.test_idx, y_true=y_true, proba=np.column_stack([1 - s, s]),
                             classes=np.array([negative, positive]), values=labels)
    return PredictionSet(rows=state.test_idx, y_true=y_true, classes=classes, values=labels)
