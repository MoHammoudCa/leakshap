"""Leakage detectors. Each one can ``detect`` a leak and ``fix`` it.

Week 1 covers three of the five leakage types:

* ``ExactDuplicateDetector``  - test rows whose features exactly match a training row
* ``NearDuplicateDetector``   - test rows that are almost identical to a training row
* ``GroupLeakageDetector``    - the same entity (patient, user, ...) in both splits

Temporal leakage and target-proxy features follow in week 2.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors

from leakshap.core.findings import Finding
from leakshap.core.state import AuditState


class Detector(ABC):
    """Base class for one leakage type."""

    leak_type: ClassVar[str]

    @abstractmethod
    def detect(self, state: AuditState) -> Finding:
        """Inspect the state and report what leaks were found."""

    @abstractmethod
    def fix(self, state: AuditState) -> AuditState:
        """Return a new state with this leak removed."""

    def _no_leak(self, message: str, **details: object) -> Finding:
        return Finding(self.leak_type, False, 0, 0.0, message, dict(details))


def _row_hashes(frame: pd.DataFrame) -> np.ndarray:
    """One 64-bit hash per row, independent of the row index."""
    return pd.util.hash_pandas_object(frame, index=False).to_numpy()


class ExactDuplicateDetector(Detector):
    """Test rows whose feature values exactly match at least one training row.

    The label is deliberately left out of the comparison: a test row with the same
    features as a training row leaks even when the two labels differ.
    """

    leak_type = "exact_duplicates"

    def _leaking_test_positions(self, state: AuditState) -> np.ndarray:
        cols = state.feature_columns
        train_hashes = set(_row_hashes(state.train[cols]).tolist())
        test_hashes = _row_hashes(state.test[cols])
        mask = np.fromiter((h in train_hashes for h in test_hashes), dtype=bool, count=len(test_hashes))
        return state.test_idx[mask]

    def detect(self, state: AuditState) -> Finding:
        leaking = self._leaking_test_positions(state)
        n = len(leaking)
        if n == 0:
            return self._no_leak("No test row is an exact copy of a training row.")
        share = n / len(state.test_idx)
        return Finding(
            self.leak_type,
            True,
            n,
            share,
            f"{n} test rows ({share:.1%}) are exact copies of training rows.",
            {"test_rows": leaking},
        )

    def fix(self, state: AuditState) -> AuditState:
        leaking = self._leaking_test_positions(state)
        return state.with_split(state.train_idx, np.setdiff1d(state.test_idx, leaking))


class NearDuplicateDetector(Detector):
    """Test rows that are almost, but not exactly, copies of a training row.

    Numeric features are standardised with the training mean and standard deviation.
    The typical spacing of the data is the median distance from a training row to its
    nearest other training row. A test row is flagged when its distance to the
    nearest training row is below ``ratio`` times that typical spacing, i.e. it sits
    far closer to a training row than training rows sit to each other. Exact copies
    (distance 0) are left to ``ExactDuplicateDetector`` so the two leak types never
    overlap. Only numeric columns are compared.

    Args:
        ratio: Fraction of the typical spacing below which a test row is a near copy.
        max_reference_rows: Training rows sampled to estimate the typical spacing.
    """

    leak_type = "near_duplicates"

    def __init__(self, ratio: float = 0.05, max_reference_rows: int = 5000) -> None:
        if not 0 < ratio < 1:
            raise ValueError("ratio must be between 0 and 1.")
        self.ratio = ratio
        self.max_reference_rows = max_reference_rows

    @staticmethod
    def _numeric_columns(state: AuditState) -> list[str]:
        frame = state.data[state.feature_columns]
        return frame.select_dtypes(include="number").columns.tolist()

    def _scan(self, state: AuditState) -> tuple[np.ndarray, float | None, list[str]]:
        cols = self._numeric_columns(state)
        if not cols or len(state.train_idx) < 3:
            return np.array([], dtype=int), None, cols

        train = state.train[cols].to_numpy(dtype=float)
        test = state.test[cols].to_numpy(dtype=float)
        mean = np.nanmean(train, axis=0)
        std = np.nanstd(train, axis=0)
        std[std == 0] = 1.0
        train = np.nan_to_num((train - mean) / std)
        test = np.nan_to_num((test - mean) / std)

        rng = state.rng(offset=101)
        ref_n = min(len(train), self.max_reference_rows)
        ref = train[rng.choice(len(train), size=ref_n, replace=False)]
        ref_dist = NearestNeighbors(n_neighbors=2).fit(ref).kneighbors(ref)[0][:, 1]
        positive = ref_dist[ref_dist > 0]
        if positive.size == 0:
            return np.array([], dtype=int), None, cols
        threshold = float(self.ratio * np.median(positive))

        dist = NearestNeighbors(n_neighbors=1).fit(train).kneighbors(test)[0][:, 0]
        mask = (dist > 0) & (dist <= threshold)
        return state.test_idx[mask], threshold, cols

    def detect(self, state: AuditState) -> Finding:
        leaking, threshold, cols = self._scan(state)
        if not cols:
            return self._no_leak("Skipped: there are no numeric feature columns to compare.")
        n = len(leaking)
        details = {"test_rows": leaking, "threshold": threshold, "columns": cols}
        if n == 0:
            return self._no_leak("No test row is a near copy of a training row.", **details)
        share = n / len(state.test_idx)
        return Finding(
            self.leak_type,
            True,
            n,
            share,
            f"{n} test rows ({share:.1%}) are near copies of training rows.",
            details,
        )

    def fix(self, state: AuditState) -> AuditState:
        leaking, _, _ = self._scan(state)
        return state.with_split(state.train_idx, np.setdiff1d(state.test_idx, leaking))


class GroupLeakageDetector(Detector):
    """The same entity (patient, customer, device, ...) appears in both splits.

    The fix re-splits all audited rows with ``GroupShuffleSplit`` so every group lands
    entirely in train or entirely in test, keeping the original test fraction.

    Args:
        group_col: The entity column. If ``None``, ``state.group_col`` is used.
    """

    leak_type = "group_leakage"

    def __init__(self, group_col: str | None = None) -> None:
        self.group_col = group_col

    def _column(self, state: AuditState) -> str | None:
        return self.group_col or state.group_col

    def detect(self, state: AuditState) -> Finding:
        col = self._column(state)
        if col is None:
            return self._no_leak("Skipped: no group column was chosen.")
        train_groups = set(state.train[col].dropna().unique().tolist())
        test_groups = state.test[col]
        mask = test_groups.isin(train_groups).to_numpy()
        shared = sorted(set(test_groups[mask].unique().tolist()), key=str)
        n = int(mask.sum())
        if n == 0:
            return self._no_leak(f"No value of '{col}' appears in both splits.", group_col=col)
        share = n / len(state.test_idx)
        return Finding(
            self.leak_type,
            True,
            n,
            share,
            f"{len(shared)} groups of '{col}' appear in both splits, covering {n} test rows ({share:.1%}).",
            {"group_col": col, "shared_groups": shared, "test_rows": state.test_idx[mask]},
        )

    def fix(self, state: AuditState) -> AuditState:
        col = self._column(state)
        if col is None:
            return state
        rows = np.sort(np.concatenate([state.train_idx, state.test_idx]))
        groups = state.data[col].iloc[rows].astype(str).to_numpy()
        splitter = GroupShuffleSplit(n_splits=1, test_size=state.test_fraction, random_state=state.seed)
        train_pos, test_pos = next(splitter.split(rows, groups=groups))
        return state.with_split(rows[train_pos], rows[test_pos])


def suggest_group_columns(data: pd.DataFrame, target: str, max_suggestions: int = 3) -> list[str]:
    """Guess which columns identify entities, so the GUI can pre-select one.

    A good candidate is a non-float column whose values repeat (several rows per
    value) but which still has many distinct values. Candidates are ranked by how
    close the number of distinct values is to the number of rows, among columns that
    repeat on average at least twice.
    """
    n = len(data)
    scored: list[tuple[float, str]] = []
    for col in data.columns:
        if col == target:
            continue
        series = data[col]
        if pd.api.types.is_float_dtype(series):
            continue
        n_unique = series.nunique(dropna=True)
        if n_unique < 2 or n_unique > n / 2:
            continue
        scored.append((n_unique / n, col))
    scored.sort(reverse=True)
    return [col for _, col in scored[:max_suggestions]]
