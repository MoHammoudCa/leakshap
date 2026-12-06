from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from leakdeflator.core.errors import InputError
from leakdeflator.core.findings import Finding

DEFAULT_SEED = 42

STREAM_DETECT = 1
STREAM_SPLIT = 2
STREAM_MODEL = 3
STREAM_BOOTSTRAP = 4
STREAM_BASELINE = 5
STREAM_REPEAT = 6
STREAM_RESAMPLE = 7


@dataclass
class AuditState:
    """The data, the train/test split and the column roles for one audit.

    Rows are referred to by position (0 to n-1). Fixes never change a state;
    they return a new one. `resample` asks the model to oversample the training rows
    before fitting (set by the oversampling fix), e.g. {"method": "smote", "k": 5,
    "targets": {"1": 1.0}}.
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
    allow_empty_test: bool = field(default=False, repr=False)
    resample: dict | None = None

    def __post_init__(self) -> None:
        self.data = self.data.reset_index(drop=True)
        self.train_idx = np.asarray(self.train_idx, dtype=int)
        self.test_idx = np.asarray(self.test_idx, dtype=int)
        self._validate()

    def _validate(self) -> None:
        n = len(self.data)
        if self.target not in self.data.columns:
            raise InputError(f"Target column '{self.target}' is not in the data.")
        for name in (self.group_col, self.time_col, self.id_col):
            if name is not None and name not in self.data.columns:
                raise InputError(f"Column '{name}' is not in the data.")
        if len(self.train_idx) == 0 or (len(self.test_idx) == 0 and not self.allow_empty_test):
            raise InputError("Both the training and the test set must contain rows.")
        for label, idx in (("train", self.train_idx), ("test", self.test_idx)):
            if len(idx) == 0:
                continue
            if idx.min() < 0 or idx.max() >= n:
                raise InputError(f"The {label} indices point outside the data (0..{n - 1}).")
            if len(np.unique(idx)) != len(idx):
                raise InputError(f"The {label} indices contain repeated rows.")
        if len(np.intersect1d(self.train_idx, self.test_idx)) > 0:
            raise InputError("A row cannot be in both the training and the test set.")

    @classmethod
    def from_split_labels(cls, data: pd.DataFrame, target: str, split, **kwargs) -> AuditState:
        """Build a state from one "train" / "test" label per row; other labels are ignored."""
        labels = pd.Series(list(split)).astype(str).str.strip().str.lower().to_numpy()
        if len(labels) != len(data):
            raise InputError("The split labels must have one entry per data row.")
        train_idx = np.flatnonzero(labels == "train")
        test_idx = np.flatnonzero(labels == "test")
        return cls(data=data, target=target, train_idx=train_idx, test_idx=test_idx, **kwargs)

    @property
    def feature_columns(self) -> list[str]:
        """Every column except the target, group, time and ID columns."""
        excluded = {self.target, self.group_col, self.time_col, self.id_col}
        return [c for c in self.data.columns if c not in excluded]

    @property
    def train(self) -> pd.DataFrame:
        return self.data.iloc[self.train_idx]

    @property
    def test(self) -> pd.DataFrame:
        return self.data.iloc[self.test_idx]

    @property
    def test_fraction(self) -> float:
        total = len(self.train_idx) + len(self.test_idx)
        return len(self.test_idx) / total if total else 0.0

    def rng(self, stream: int = 0) -> np.random.Generator:
        """A random generator for one stream of the global seed."""
        return np.random.default_rng(np.random.SeedSequence(self.seed, spawn_key=(stream,)))

    def child_seed(self, stream: int) -> int:
        """An integer seed for one stream, for scikit-learn's random_state."""
        sequence = np.random.SeedSequence(self.seed, spawn_key=(stream,))
        return int(sequence.generate_state(1)[0])

    def with_split(self, train_idx, test_idx) -> AuditState:
        """A copy with a new split. The test set may be empty."""
        return replace(self, train_idx=np.asarray(train_idx), test_idx=np.asarray(test_idx),
                       findings={}, allow_empty_test=True)

    def without_features(self, columns) -> AuditState:
        """A copy without the given feature columns."""
        protected = {self.target, self.group_col, self.time_col, self.id_col}
        bad = [c for c in columns if c in protected]
        if bad:
            raise InputError(f"Cannot drop protected columns: {bad}")
        return replace(self, data=self.data.drop(columns=list(columns)), findings={})

    def with_column(self, name: str, values) -> AuditState:
        """A copy with one feature column replaced by new values."""
        if name not in self.feature_columns:
            raise InputError(f"'{name}' is not a feature column.")
        return replace(self, data=self.data.assign(**{name: values}), findings={})
