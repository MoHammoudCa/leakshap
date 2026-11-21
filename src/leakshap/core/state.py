"""AuditState: the single shared state that every part of leakshap reads and writes."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Sequence

import numpy as np
import pandas as pd

from leakshap.core.findings import Finding

DEFAULT_SEED = 42


@dataclass
class AuditState:
    """Everything one audit needs: the data, the split, the roles of columns and the seed.

    Rows are addressed by their position in ``data`` (0 .. n-1), so a split is two
    integer arrays. Fixes never modify a state in place: they return a new one.

    Args:
        data: The full dataset (train and test rows together).
        target: Name of the label column.
        train_idx: Row positions of the training set.
        test_idx: Row positions of the test set.
        seed: The one global random seed used by every random step.
        group_col: Optional column identifying entities (patient, user, ...).
        time_col: Optional column with timestamps.
        id_col: Optional row identifier column, excluded from features.
        findings: Results of detectors run on this state, keyed by leak type.
    """

    data: pd.DataFrame
    target: str
    train_idx: np.ndarray
    test_idx: np.ndarray
    seed: int = DEFAULT_SEED
    group_col: str | None = None
    time_col: str | None = None
    id_col: str | None = None
    findings: dict[str, Finding] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.data = self.data.reset_index(drop=True)
        self.train_idx = np.asarray(self.train_idx, dtype=int)
        self.test_idx = np.asarray(self.test_idx, dtype=int)
        self._validate()

    def _validate(self) -> None:
        n = len(self.data)
        if self.target not in self.data.columns:
            raise ValueError(f"Target column '{self.target}' is not in the data.")
        for name in (self.group_col, self.time_col, self.id_col):
            if name is not None and name not in self.data.columns:
                raise ValueError(f"Column '{name}' is not in the data.")
        if len(self.train_idx) == 0 or len(self.test_idx) == 0:
            raise ValueError("Both the training and the test set must contain rows.")
        for label, idx in (("train", self.train_idx), ("test", self.test_idx)):
            if idx.min() < 0 or idx.max() >= n:
                raise ValueError(f"The {label} indices point outside the data (0..{n - 1}).")
            if len(np.unique(idx)) != len(idx):
                raise ValueError(f"The {label} indices contain repeated rows.")
        if np.intersect1d(self.train_idx, self.test_idx).size > 0:
            raise ValueError("A row cannot be in both the training and the test set.")

    @classmethod
    def from_split_labels(
        cls,
        data: pd.DataFrame,
        target: str,
        split: Sequence[str],
        **kwargs: object,
    ) -> "AuditState":
        """Build a state from a per-row list of ``"train"`` / ``"test"`` labels.

        Rows with any other label (e.g. ``"validation"``) are ignored.
        """
        labels = pd.Series(list(split)).astype(str).str.strip().str.lower()
        if len(labels) != len(data):
            raise ValueError("The split labels must have one entry per data row.")
        train_idx = np.flatnonzero(labels.to_numpy() == "train")
        test_idx = np.flatnonzero(labels.to_numpy() == "test")
        return cls(data=data, target=target, train_idx=train_idx, test_idx=test_idx, **kwargs)  # type: ignore[arg-type]

    @property
    def feature_columns(self) -> list[str]:
        """Columns used as model inputs: everything except target, group, time and id."""
        excluded = {self.target, self.group_col, self.time_col, self.id_col}
        return [c for c in self.data.columns if c not in excluded]

    @property
    def train(self) -> pd.DataFrame:
        """The training rows."""
        return self.data.iloc[self.train_idx]

    @property
    def test(self) -> pd.DataFrame:
        """The test rows."""
        return self.data.iloc[self.test_idx]

    @property
    def test_fraction(self) -> float:
        """Share of the audited rows that are in the test set."""
        return len(self.test_idx) / (len(self.train_idx) + len(self.test_idx))

    def rng(self, offset: int = 0) -> np.random.Generator:
        """A random generator derived from the global seed (use ``offset`` for independent streams)."""
        return np.random.default_rng(self.seed + offset)

    def with_split(self, train_idx: np.ndarray, test_idx: np.ndarray) -> "AuditState":
        """Return a copy with a new split and no findings."""
        return replace(self, train_idx=np.asarray(train_idx), test_idx=np.asarray(test_idx), findings={})

    def without_features(self, columns: Sequence[str]) -> "AuditState":
        """Return a copy whose data no longer contains the given feature columns."""
        protected = {self.target, self.group_col, self.time_col, self.id_col}
        bad = [c for c in columns if c in protected]
        if bad:
            raise ValueError(f"Cannot drop protected columns: {bad}")
        return replace(self, data=self.data.drop(columns=list(columns)), findings={})
