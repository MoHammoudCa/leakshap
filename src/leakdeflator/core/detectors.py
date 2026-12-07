from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from leakdeflator.core.errors import InputError
from leakdeflator.core.evaluate import build_pipeline, detect_task, prepare_features, seconds_since_epoch
from leakdeflator.core.findings import Finding
from leakdeflator.core.state import STREAM_DETECT, STREAM_SPLIT, AuditState


class Detector:
    """One leakage type.

    `kind` says what the fix does:
    "test_filter" removes test rows, "resplit" makes a new split, "feature_drop" removes
    columns, "feature_fix" rebuilds a column, "train_filter" removes training rows. Only
    test filters work without retraining.

    `task` is the audit's task ("binary", "multiclass" or "regression"). The audit sets it;
    a detector used on its own guesses it from the target.
    """

    leak_type = ""
    kind = ""
    supports_filter = True
    task: str | None = None

    def task_of(self, y) -> str:
        return self.task or detect_task(pd.Series(y))

    def detect(self, state: AuditState) -> Finding:
        raise NotImplementedError

    def fix(self, state: AuditState) -> AuditState:
        raise NotImplementedError

    def filter(self, state: AuditState) -> AuditState:
        """Remove the leak by dropping test rows only (used in predictions-only mode)."""
        if self.kind == "test_filter":
            return self.fix(state)
        raise NotImplementedError(f"{type(self).__name__} cannot work without retraining.")

    def _no_leak(self, message: str, **details) -> Finding:
        return Finding(self.leak_type, False, 0, 0.0, message, details)

    def _found(self, rows: np.ndarray, state: AuditState, message: str, **details) -> Finding:
        share = len(rows) / len(state.test_idx)
        return Finding(self.leak_type, True, len(rows), share, message.format(n=len(rows), share=share), details)


def drop_test_rows(state: AuditState, rows: np.ndarray) -> AuditState:
    return state.with_split(state.train_idx, np.setdiff1d(state.test_idx, rows))


def normalise(frame: pd.DataFrame) -> pd.DataFrame:
    """Trim and lower-case text and round floats, so tiny differences don't hide a copy."""
    out = frame.copy()
    for col in out.columns:
        if pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].round(10)
        elif pd.api.types.is_object_dtype(out[col]) or pd.api.types.is_string_dtype(out[col]):
            out[col] = out[col].map(lambda v: v.strip().casefold() if isinstance(v, str) else v)
    return out


def row_hashes(frame: pd.DataFrame) -> np.ndarray:
    """One number per row that is equal for equal rows."""
    return pd.util.hash_pandas_object(frame, index=False).to_numpy()


class ExactDuplicateDetector(Detector):
    """Test rows whose features exactly match a training row (the label is ignored)."""

    leak_type = "exact_duplicates"
    kind = "test_filter"

    def __init__(self, normalise: bool = True) -> None:
        self.normalise = normalise

    def _hashes(self, state: AuditState) -> np.ndarray:
        frame = state.data[state.feature_columns]
        if self.normalise:
            frame = normalise(frame)
        return row_hashes(frame)

    def leaking_rows(self, state: AuditState) -> np.ndarray:
        hashes = self._hashes(state)
        in_train = np.isin(hashes[state.test_idx], hashes[state.train_idx])
        return state.test_idx[in_train]

    def matches(self, state: AuditState, rows) -> dict:
        """For each copied row, the first training row it copies (used to explain removed rows)."""
        hashes = self._hashes(state)
        first = pd.Series(state.train_idx, index=hashes[state.train_idx])
        first = first[~first.index.duplicated()]
        return {int(r): int(first[hashes[r]]) for r in rows if hashes[r] in first.index}

    def detect(self, state: AuditState) -> Finding:
        rows = self.leaking_rows(state)
        if len(rows) == 0:
            return self._no_leak("No test row is an exact copy of a training row.")
        return self._found(rows, state, "{n} test rows ({share:.1%}) are exact copies of training rows.",
                           test_rows=rows)

    def fix(self, state: AuditState) -> AuditState:
        return drop_test_rows(state, self.leaking_rows(state))


class NearDuplicateDetector(Detector):
    """Test rows that are almost copies of a training row.

    A test row is flagged when its distance to the nearest training row is below
    `ratio` times the median distance between neighbouring training rows.
    Numbers are standardised first, and rows are only compared with rows that have
    the same values in the text columns. Exact copies are left to ExactDuplicateDetector.

    Left to itself the bar is 0.10 when there are at least six numeric features and 0.05
    with fewer. With few features, unrelated rows land close to each other by chance: in
    simulated data with nothing planted, 0.10 flagged a row in up to 38% of datasets with
    three features and in none with six or more. A `ratio` given by hand is always used.
    """

    leak_type = "near_duplicates"
    kind = "test_filter"

    RATIO = 0.10           # the bar with enough numeric features
    RATIO_FEW = 0.05       # the bar with fewer
    MIN_FEATURES = 6       # "enough": from here on, 0.10 flagged no clean simulated dataset
    WEAK_BELOW = 3         # with one or two features even 0.05 flags ordinary rows often

    def __init__(self, ratio: float | None = None, max_reference_rows: int = 5000) -> None:
        if ratio is not None and not 0 < ratio < 1:
            raise ValueError("ratio must be between 0 and 1.")
        self.ratio = ratio
        self.max_reference_rows = max_reference_rows

    def ratio_for(self, state: AuditState) -> float:
        """The bar used on this data: the one given, or the one that fits its number of features."""
        if self.ratio is not None:
            return self.ratio
        numeric, _ = self._columns(state)
        return self.RATIO if len(numeric) >= self.MIN_FEATURES else self.RATIO_FEW

    def _columns(self, state: AuditState) -> tuple[list[str], list[str]]:
        frame = state.data[state.feature_columns]
        numeric = frame.select_dtypes(include="number").columns.tolist()
        half = max(1, len(frame) // 2)
        text = [c for c in frame.columns if c not in numeric and frame[c].nunique(dropna=False) <= half]
        return numeric, text

    def _standardise(self, state: AuditState, numeric: list[str]) -> np.ndarray:
        values = state.data[numeric].to_numpy(dtype=float)
        train = values[state.train_idx]
        mean = np.nan_to_num(np.nanmean(train, axis=0))
        std = np.nanstd(train, axis=0)
        std[~np.isfinite(std) | (std == 0)] = 1.0
        return np.nan_to_num((values - mean) / std)

    def _threshold(self, state: AuditState, Z: np.ndarray) -> float | None:
        n_ref = min(len(state.train_idx), self.max_reference_rows)
        sample = state.rng(STREAM_DETECT).choice(state.train_idx, size=n_ref, replace=False)
        distances = NearestNeighbors(n_neighbors=2).fit(Z[sample]).kneighbors(Z[sample])[0][:, 1]
        distances = distances[distances > 0]
        if len(distances) == 0:
            return None
        return float(self.ratio_for(state) * np.median(distances))

    def _scan(self, state: AuditState) -> tuple[np.ndarray, float | None, list[str]]:
        numeric, text = self._columns(state)
        empty = np.array([], dtype=int)
        if not numeric or len(state.train_idx) < 3:
            return empty, None, numeric

        Z = self._standardise(state, numeric)
        threshold = self._threshold(state, Z)
        if threshold is None:
            return empty, None, numeric

        blocks = self._blocks(state, text)
        flagged = []
        for block in np.unique(blocks[state.test_idx]):
            train_rows = state.train_idx[blocks[state.train_idx] == block]
            test_rows = state.test_idx[blocks[state.test_idx] == block]
            if len(train_rows) == 0:
                continue
            distances = NearestNeighbors(n_neighbors=1).fit(Z[train_rows]).kneighbors(Z[test_rows])[0][:, 0]
            flagged.append(test_rows[distances <= threshold])

        near = np.concatenate(flagged) if flagged else empty
        exact = ExactDuplicateDetector().leaking_rows(state)
        return np.setdiff1d(near, exact), threshold, numeric

    def _blocks(self, state: AuditState, text: list[str]) -> np.ndarray:
        """Rows are only compared with rows that have the same text values."""
        if text:
            return row_hashes(normalise(state.data[text]))
        return np.zeros(len(state.data), dtype=np.uint64)

    def leaking_rows(self, state: AuditState) -> np.ndarray:
        return self._scan(state)[0]

    def matches(self, state: AuditState, rows) -> dict:
        """For each near copy, its nearest training row (used to explain removed rows)."""
        rows = np.asarray(rows, dtype=int)
        numeric, text = self._columns(state)
        if not numeric or len(rows) == 0 or len(state.train_idx) == 0:
            return {}
        Z = self._standardise(state, numeric)
        blocks = self._blocks(state, text)
        found = {}
        for block in np.unique(blocks[rows]):
            train_rows = state.train_idx[blocks[state.train_idx] == block]
            near_rows = rows[blocks[rows] == block]
            if len(train_rows) == 0:
                continue
            nearest = NearestNeighbors(n_neighbors=1).fit(Z[train_rows]).kneighbors(Z[near_rows])[1][:, 0]
            found.update(zip(near_rows.tolist(), train_rows[nearest].tolist()))
        return found

    def detect(self, state: AuditState) -> Finding:
        rows, threshold, numeric = self._scan(state)
        if not numeric:
            return self._no_leak("Skipped: there are no numeric feature columns to compare.")
        few = len(numeric) < self.WEAK_BELOW
        details = {"test_rows": rows, "threshold": threshold, "columns": numeric,
                   "ratio": self.ratio_for(state), "few_features": few}
        if len(rows) == 0:
            return self._no_leak("No test row is a near copy of a training row.", **details)
        message = "{n} test rows ({share:.1%}) are near copies of training rows."
        if few:
            number = "one numeric feature" if len(numeric) == 1 else "two numeric features"
            message += (f" The rows are compared on {number} only, where unrelated rows are often this close"
                        " by chance: look at the rows before removing them.")
        return self._found(rows, state, message, **details)

    def fix(self, state: AuditState) -> AuditState:
        return drop_test_rows(state, self.leaking_rows(state))


class GroupLeakageDetector(Detector):
    """The same entity (patient, customer, ...) appears in both train and test.

    The fix makes a new split where each group is entirely in train or in test.
    Classification keeps the class balance with StratifiedGroupKFold.
    """

    leak_type = "group_leakage"
    kind = "resplit"

    def __init__(self, group_col: str | None = None) -> None:
        self.group_col = group_col

    def _column(self, state: AuditState) -> str | None:
        return self.group_col or state.group_col

    def labels(self, state: AuditState) -> np.ndarray | None:
        """One group label per row, or None when there are no groups."""
        col = self._column(state)
        return None if col is None else state.data[col].astype(str).to_numpy()

    def leaking_rows(self, state: AuditState) -> np.ndarray:
        groups = self.labels(state)
        if groups is None:
            return np.array([], dtype=int)
        shared = np.isin(groups[state.test_idx], groups[state.train_idx])
        return state.test_idx[shared]

    def detect(self, state: AuditState) -> Finding:
        col = self._column(state)
        if col is None:
            return self._no_leak("Skipped: no group column was chosen.")
        rows = self.leaking_rows(state)
        if len(rows) == 0:
            return self._no_leak(f"No value of '{col}' appears in both splits.", group_col=col)
        shared = sorted(set(self.labels(state)[rows]))
        message = f"{len(shared)} groups of '{col}' appear in both splits, covering {{n}} test rows ({{share:.1%}})."
        return self._found(rows, state, message, group_col=col, shared_groups=shared, test_rows=rows)

    def fix(self, state: AuditState) -> AuditState:
        labels = self.labels(state)
        if labels is None:
            return state
        rows = np.sort(np.concatenate([state.train_idx, state.test_idx]))
        groups = labels[rows]
        seed = state.child_seed(STREAM_SPLIT)
        n_splits = max(2, round(1 / state.test_fraction))
        task = self.task_of(state.data[state.target].iloc[rows])

        if task != "regression" and len(np.unique(groups)) >= n_splits:
            y = state.data[state.target].astype(str).to_numpy()[rows]
            splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            train_pos, test_pos = next(splitter.split(rows, y, groups=groups))
        else:
            splitter = GroupShuffleSplit(n_splits=1, test_size=state.test_fraction, random_state=seed)
            train_pos, test_pos = next(splitter.split(rows, groups=groups))
        return state.with_split(rows[train_pos], rows[test_pos])

    def filter(self, state: AuditState) -> AuditState:
        """Drop test rows whose group is also in train."""
        return drop_test_rows(state, self.leaking_rows(state))


class HiddenGroupDetector(GroupLeakageDetector):
    """Finds an entity ID that nobody marked, such as age + sex in repeated patient visits.

    Candidate keys are one or two discrete columns. A key looks like a hidden ID when rows
    that share it are each other's nearest neighbour in the remaining numeric columns much
    more often than chance ("lift"). The best key above `min_lift` is then used as the
    group column. Used only when no group column was given.

    A real ID is nominal: rows with nearby values (age 71 and age 72) belong to different
    entities. So the lift for equal values must be at least `min_nominal_ratio` times the
    "near-lift" for nearby-but-different values. This rules out smooth measurements, such
    as neighbouring pixels in images, where nearby values match almost as well as equal ones.

    A hidden key can merge several real entities into one group. The fix then stays
    leak-free but is stricter than splitting by the true ID, so the corrected score is
    conservative.

    With a date-time column, columns that the calendar date or the hour of day decides
    (weekday, month, season, holiday, hour) say when a row was measured, not who was
    measured, so they are not candidates.
    """

    leak_type = "hidden_groups"

    def __init__(self, min_lift: float = 3.0, min_groups: int = 5, max_candidates: int = 10,
                 max_rows: int = 20000, min_nominal_ratio: float = 4.0) -> None:
        super().__init__()
        self.min_lift = min_lift
        self.min_nominal_ratio = min_nominal_ratio
        self.min_groups = min_groups
        self.max_candidates = max_candidates
        self.max_rows = max_rows
        # Columns left out when rows are compared. The audit puts target encodings here: rows of one
        # category share the encoded value because it was computed from the category, not because the
        # same entity was measured twice.
        self.ignore: frozenset = frozenset()
        self._cache = {}

    @staticmethod
    def calendar_columns(state: AuditState) -> set[str]:
        """Feature columns that the calendar date, the hour, the weekday or the month decides.

        "Decides" allows a few rows that disagree (CALENDAR_AGREEMENT): a copied record or a
        typo must not turn the weekday into a person.
        """
        col = state.time_col
        if col is None or col not in state.data.columns:
            return set()
        series = state.data[col]
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_datetime64_any_dtype(series):
            return set()                      # plain numbers (a step count) have no calendar
        try:
            seconds, _ = parse_time(series)
        except InputError:
            return set()
        stamps = pd.to_datetime(np.floor(seconds), unit="s")
        parts = [stamps.normalize(), stamps.hour, stamps.day_of_week, stamps.month]
        # a part decides nothing when most of its values hold a single row (one visit per day)
        parts = [np.asarray(p) for p in parts if pd.Series(p).duplicated(keep=False).mean() >= 0.5]
        found = set()
        for name in state.feature_columns:
            values = state.data[name].astype(str)
            if values.nunique() < 2:
                continue
            for part in parts:
                # share of rows that carry the most common value of their date (or hour, ...)
                counts = pd.DataFrame({"part": part, "value": values.to_numpy()}).value_counts()
                if counts.groupby(level="part").max().sum() >= CALENDAR_AGREEMENT * len(values):
                    found.add(name)
                    break
        return found

    def _candidates(self, state: AuditState) -> list[str]:
        candidates = []
        calendar = self.calendar_columns(state)
        for col in state.feature_columns:
            if col in calendar:
                continue
            series = state.data[col]
            n_unique = series.nunique()
            if not 2 <= n_unique <= len(series) / 2:
                continue
            is_number = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
            if is_number and not (series.dropna() % 1 == 0).all():
                continue
            candidates.append((n_unique, col))
        candidates.sort(reverse=True)
        return [col for _, col in candidates[:self.max_candidates]]

    @staticmethod
    def near_lift(keys: pd.DataFrame, nearest: np.ndarray, rng) -> float:
        """How much more often neighbours share nearby-but-different key values than random pairs."""
        def near_share(other: np.ndarray) -> float:
            equal = np.ones(len(keys), dtype=bool)
            near = np.ones(len(keys), dtype=bool)
            for col in keys.columns:
                a = keys[col].to_numpy()
                b = a[other]
                equal &= a == b
                if pd.api.types.is_numeric_dtype(keys[col]):
                    near &= np.abs(a.astype(float) - b.astype(float)) <= 1
                else:
                    near &= a == b
            return float(np.mean(near & ~equal))

        chance = near_share(rng.permutation(len(keys)))
        if chance == 0:
            return 0.0
        return near_share(nearest) / chance

    def search(self, state: AuditState) -> dict | None:
        """Find the best hidden ID: its columns, lift and number of groups (or None)."""
        cache_key = (id(state.data), state.seed, self.ignore)
        if cache_key in self._cache:
            return self._cache[cache_key]

        candidates = self._candidates(state)
        others = [c for c in state.feature_columns if c not in candidates and c not in self.ignore]
        numeric = state.data[others].select_dtypes(include="number")
        if not candidates or numeric.shape[1] == 0:
            self._cache[cache_key] = None
            return None

        rows = np.concatenate([state.train_idx, state.test_idx])
        repeated = pd.Series(row_hashes(state.data[state.feature_columns].iloc[rows])).duplicated().to_numpy()
        rows = rows[~repeated]
        if len(rows) > self.max_rows:
            rows = state.rng(STREAM_DETECT).choice(rows, size=self.max_rows, replace=False)
        values = numeric.iloc[rows]
        Z = ((values - values.mean()) / values.std().replace(0, 1)).fillna(0).to_numpy()
        nearest = NearestNeighbors(n_neighbors=2).fit(Z).kneighbors(Z)[1][:, 1]

        best = None
        keys = [[c] for c in candidates] + [[a, b] for i, a in enumerate(candidates) for b in candidates[i + 1:]]
        for key_cols in keys:
            labels = state.data[key_cols].astype(str).agg("|".join, axis=1).to_numpy()[rows]
            n_groups = len(np.unique(labels))
            if n_groups < self.min_groups:
                continue
            observed = np.mean(labels[nearest] == labels)
            shares = pd.Series(labels).value_counts(normalize=True)
            lift = observed / float((shares ** 2).sum())
            candidate = (lift, -len(key_cols), key_cols, n_groups)
            if lift < self.min_lift or (best is not None and candidate[:2] <= best[:2]):
                continue
            keys = state.data[key_cols].iloc[rows].reset_index(drop=True)
            near = self.near_lift(keys, nearest, state.rng(STREAM_DETECT))
            if lift >= self.min_nominal_ratio * near:
                best = candidate + (near,)

        result = None
        if best is not None:
            result = {"columns": best[2], "lift": float(best[0]), "n_groups": best[3], "near_lift": float(best[4])}
        self._cache[cache_key] = result
        return result

    def labels(self, state: AuditState) -> np.ndarray | None:
        found = self.search(state)
        if found is None:
            return None
        return state.data[found["columns"]].astype(str).agg("|".join, axis=1).to_numpy()

    def detect(self, state: AuditState) -> Finding:
        found = self.search(state)
        if found is None:
            return self._no_leak("No hidden ID columns were found.")
        names = " + ".join(f"'{c}'" for c in found["columns"])
        rows = self.leaking_rows(state)
        details = {"key_columns": found["columns"], "lift": found["lift"], "n_groups": found["n_groups"],
                   "test_rows": rows}
        if len(rows) == 0:
            return self._no_leak(f"{names} looks like a hidden ID, but no value appears in both splits.", **details)
        message = (f"Rows sharing {names} look like repeated measurements of the same entity "
                   f"({found['lift']:.1f}x more similar than chance); {{n}} test rows ({{share:.1%}}) "
                   f"share a value with training rows. If this is right, add the real ID as the group "
                   f"column; grouping by {names} is stricter and gives a conservative estimate.")
        return self._found(rows, state, message, **details)


CALENDAR_AGREEMENT = 0.9  # share of rows that must follow the calendar


NUMERIC_DATE = r"^\s*(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{2,4})\b"
TIME_ZONE = r"\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?\s*(?:[Zz]|[+-]\d{2}(?::?\d{2})?)$"   # a zone after a time


def parse_time(series: pd.Series, date_format: str | None = None) -> tuple[np.ndarray, str | None]:
    """Read a time column as numbers (seconds for dates), with a note when dates are ambiguous.

    Numbers are used as they are. Text dates are read with `date_format` when it is
    given; otherwise as ISO 8601 (2021-03-04) first. Other dates such as 03/04/2021
    are read day/month or month/day according to the data: a first number above 12
    means day/month, a second number above 12 means month/day. When nothing decides
    it, they are read month/day (pandas' default) and the note says so. Times with
    UTC offsets are converted to UTC; dates without one count as UTC. A column mixing
    both is read in two groups (pandas versions disagree on such a column) and the
    note says so.
    """
    name = series.name
    if series.isna().any():
        raise InputError(f"The time column '{name}' has missing values.")
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        return series.to_numpy(dtype=float), None
    if pd.api.types.is_datetime64_any_dtype(series):
        return seconds_since_epoch(pd.to_datetime(series, utc=True)), None
    text = series.astype(str).str.strip()
    zoned = text.str.contains(TIME_ZONE, regex=True).to_numpy()
    if not zoned.any() or zoned.all():
        return read_text_dates(text, date_format, text)
    values = np.empty(len(text))
    notes = []
    for part in (zoned, ~zoned):
        values[part], note = read_text_dates(text[part], date_format, text)
        if note is not None and note not in notes:
            notes.append(note)
    notes.append(f"Some dates in '{name}' have a time zone and others do not; dates without one were read as UTC.")
    return values, " ".join(notes)


def read_text_dates(text: pd.Series, date_format: str | None, whole: pd.Series) -> tuple[np.ndarray, str | None]:
    """Read text dates all written the same way; day/month order is decided on the `whole` column."""
    name = whole.name
    if date_format is not None:
        try:
            return seconds_since_epoch(pd.to_datetime(text, format=date_format, utc=True)), None
        except (ValueError, TypeError) as exc:
            raise InputError(f"The time column '{name}' does not match the date format '{date_format}'.") from exc
    try:
        return seconds_since_epoch(pd.to_datetime(text, format="ISO8601", utc=True)), None
    except (ValueError, TypeError):
        pass
    day_first, note = day_or_month_first(whole)
    try:
        return seconds_since_epoch(pd.to_datetime(text, format="mixed", dayfirst=day_first, utc=True)), note
    except (ValueError, TypeError) as exc:
        raise InputError(f"The time column '{name}' could not be read as dates or numbers.") from exc


def day_or_month_first(text: pd.Series) -> tuple[bool, str | None]:
    """Whether dates such as 03/04/2021 are day/month, decided by the data, and a note if undecided."""
    parts = text.str.extract(NUMERIC_DATE)
    parts = parts.dropna()
    if parts.empty:
        return False, None
    first, second = parts[0].astype(int), parts[1].astype(int)
    day_first, month_first = (first > 12).any(), (second > 12).any()
    if day_first and month_first:
        a, b = text[first.idxmax()], text[second.idxmax()]
        raise InputError(f"The time column '{text.name}' mixes day/month and month/day dates (for example "
                         f"'{a}' and '{b}'). Give its date format, such as %d/%m/%Y.")
    if day_first or month_first:
        return bool(day_first), None
    differs = first != second
    if not differs.any():
        return False, None
    example = text[differs.idxmax()]
    return False, (f"Dates in '{text.name}' such as '{example}' could be day/month or month/day; they were "
                   f"read as month/day. Give the date format (such as %d/%m/%Y) to be sure.")


def to_time(series: pd.Series, date_format: str | None = None) -> np.ndarray:
    """Read a time column as numbers (seconds for dates)."""
    return parse_time(series, date_format)[0]


class TemporalLeakageDetector(Detector):
    """Some test rows are older than some training rows, so the model learns from the future.

    The fix puts the newest rows in test. `gap` optionally drops training rows
    just before the cutoff (seconds for dates, column units for numbers).
    `date_format` (such as "%d/%m/%Y") reads text dates exactly; without it, see
    `parse_time`.
    """

    leak_type = "temporal_leakage"
    kind = "resplit"

    def __init__(self, time_col: str | None = None, tolerance: float = 0.0, gap: float = 0.0,
                 date_format: str | None = None) -> None:
        if not 0 <= tolerance < 1:
            raise ValueError("tolerance must be between 0 and 1.")
        self.time_col = time_col
        self.tolerance = tolerance
        self.gap = gap
        self.date_format = date_format

    def _column(self, state: AuditState) -> str | None:
        return self.time_col or state.time_col

    def _early_test_rows(self, state: AuditState, t: np.ndarray) -> np.ndarray:
        latest_train = t[state.train_idx].max()
        return state.test_idx[t[state.test_idx] < latest_train]

    def detect(self, state: AuditState) -> Finding:
        col = self._column(state)
        if col is None:
            return self._no_leak("Skipped: no time column was chosen.")
        t, note = parse_time(state.data[col], self.date_format)
        rows = self._early_test_rows(state, t)
        details = {"time_col": col} if note is None else {"time_col": col, "date_note": note}
        extra = "" if note is None else " " + note
        if len(rows) / len(state.test_idx) <= self.tolerance:
            return self._no_leak(f"Every test row is at or after the latest training row in '{col}'.{extra}",
                                 **details)
        message = f"{{n}} test rows ({{share:.1%}}) are older than some training rows in '{col}'."
        message += extra.replace("{", "{{").replace("}", "}}")
        return self._found(rows, state, message, test_rows=rows, **details)

    def fix(self, state: AuditState) -> AuditState:
        col = self._column(state)
        if col is None:
            return state
        t = to_time(state.data[col], self.date_format)
        rows = np.concatenate([state.train_idx, state.test_idx])
        rows = rows[np.argsort(t[rows], kind="stable")]
        n_test = max(1, round(state.test_fraction * len(rows)))
        cutoff = t[rows[len(rows) - n_test]]
        test = rows[t[rows] >= cutoff]
        train = rows[t[rows] < cutoff - self.gap]
        if len(train) == 0 or len(test) == 0:
            raise InputError("A time-based split is impossible: all rows share the same timestamp.")
        return state.with_split(np.sort(train), np.sort(test))

    def filter(self, state: AuditState) -> AuditState:
        """Keep only test rows at or after the latest training row."""
        col = self._column(state)
        if col is None:
            return state
        return drop_test_rows(state, self._early_test_rows(state, to_time(state.data[col], self.date_format)))


def skill(score: float, task: str) -> float:
    """How far a score is above chance: (AUC - 0.5) / 0.5, or the R² itself."""
    return score if task == "regression" else (score - 0.5) / 0.5


def encode_alone(series: pd.Series) -> np.ndarray:
    """One feature as model input: numbers plus a missing flag, or text as category codes."""
    col = prepare_features(series.to_frame()).iloc[:, 0]
    if pd.api.types.is_numeric_dtype(col):
        values = col.to_numpy(dtype=float)
        missing = np.isnan(values)
        fill = np.nanmedian(values) if (~missing).any() else 0.0
        return np.column_stack([np.where(missing, fill, values), missing])
    codes = pd.Categorical(col.astype(str).where(col.notna(), "<missing>")).codes
    return codes.reshape(-1, 1).astype(float)


@dataclass
class AloneCheck:
    """Scores one input alone against the target: a small tree, cross-validated on training rows.

    The folds follow the group column when there is one, so an entity never sits on both
    sides of a fold. `scoring` is "r2", "roc_auc" or "roc_auc_ovr".
    """

    rows: np.ndarray
    y: np.ndarray
    task: str
    cv: object
    groups: np.ndarray | None
    scoring: str
    tree: object
    seed: int

    def score(self, X: np.ndarray, y: np.ndarray | None = None, scoring: str | None = None) -> float:
        y = self.y if y is None else y
        return float(np.mean(cross_val_score(self.tree, X, y, groups=self.groups, cv=self.cv,
                                             scoring=scoring or self.scoring)))


def alone_check(state: AuditState, detector: Detector, max_rows: int = 20000) -> AloneCheck | None:
    """Set up the single-input check, or None when a class has too few rows to cross-validate."""
    rows = state.train_idx
    if len(rows) > max_rows:
        rows = np.sort(state.rng(STREAM_DETECT).choice(rows, size=max_rows, replace=False))
    y = state.data[state.target].to_numpy()[rows]
    task = detector.task_of(y)
    seed = state.child_seed(STREAM_DETECT)
    leaf = max(1, min(20, len(rows) // 20))
    groups = state.data[state.group_col].to_numpy()[rows] if state.group_col else None
    if groups is not None and len(np.unique(groups)) < 2:
        groups = None

    if task == "regression":
        cv = KFold(n_splits=min(5, len(rows)), shuffle=True, random_state=seed)
        scoring = "r2"
        tree = DecisionTreeRegressor(max_depth=4, min_samples_leaf=leaf, random_state=seed)
    else:
        smallest_class = int(pd.Series(y).value_counts().min())
        if smallest_class < 2:
            return None
        cv = StratifiedKFold(n_splits=min(5, smallest_class), shuffle=True, random_state=seed)
        scoring = "roc_auc" if task == "binary" else "roc_auc_ovr"
        tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=leaf, random_state=seed)

    if groups is not None:
        n_splits = min(5, len(np.unique(groups)))
        if task == "regression":
            cv = GroupKFold(n_splits=n_splits)
        else:
            cv = StratifiedGroupKFold(n_splits=min(n_splits, smallest_class), shuffle=True, random_state=seed)
    return AloneCheck(rows, y, task, cv, groups, scoring, tree, seed)


class ColumnDropDetector(Detector):
    """A detector whose fix drops columns the user has confirmed.

    Its flags are review requests. `confirmed` holds the user's choice; while it is None
    (a detector used on its own), the fix drops every flagged column. `exclude` names
    columns another detector has already claimed, so a column gets one explanation.
    """

    kind = "feature_drop"
    supports_filter = False
    needs_confirmation = True
    confirmed: list | None = None
    exclude: frozenset = frozenset()

    def scores(self, state: AuditState) -> dict:
        raise NotImplementedError

    def columns_to_drop(self, state: AuditState) -> list[str]:
        if self.confirmed is not None:
            return [c for c in self.confirmed if c in state.data.columns]
        return self.scores(state)["flagged"]

    def fix(self, state: AuditState) -> AuditState:
        columns = self.columns_to_drop(state)
        return state.without_features(columns) if columns else state


class TargetProxyDetector(ColumnDropDetector):
    """Features that predict the target almost perfectly on their own.

    Each feature is scored alone with a small decision tree and 5-fold cross-validation,
    on training rows only. A feature is flagged when its score reaches the threshold, when
    it is nearly as good as the full model, or when it carries most of the full model's
    skill above chance (`dominance`; skill is (AUC - 0.5) / 0.5, or the R² itself). The
    last two rules apply only when the full model scores at least `min_full`, so the best
    feature of a weak model is not flagged. The user confirms which ones to drop.

    With a numeric target the last two rules also apply to a feature that scores at least
    `alone_min` on its own, whatever the full model scores. A column that explains half of
    the target alone is not "the best feature of a weak model", and when all the other
    features add next to nothing to it, it looks like a noisy copy of the target. This
    finds a proxy behind a weak honest model, where the full model never reaches
    `min_full`. `alone_min=None` switches it off.
    With many features, a quick rank-based screen picks the `max_tree_features` most
    suspicious ones for the tree check.
    """

    leak_type = "target_proxy"

    def __init__(
        self,
        auc_threshold: float = 0.95,
        r2_threshold: float = 0.90,
        relative: float = 0.98,
        dominance: float = 0.90,
        min_full: float = 0.80,
        confirmed=None,
        max_rows: int = 20000,
        check_full_model: bool = True,
        max_tree_features: int = 50,
        alone_min: float | None = 0.50,
    ) -> None:
        if alone_min is not None and not 0 < alone_min <= 1:
            raise ValueError("alone_min must be between 0 and 1 (or None to switch the rule off).")
        self.auc_threshold = auc_threshold
        self.r2_threshold = r2_threshold
        self.relative = relative
        self.dominance = dominance
        self.min_full = min_full
        self.confirmed = list(confirmed) if confirmed is not None else None
        self.max_rows = max_rows
        self.check_full_model = check_full_model
        self.max_tree_features = max_tree_features
        self.alone_min = alone_min

    @staticmethod
    def quick_score(x: np.ndarray, y: np.ndarray, task: str) -> float:
        """A fast 0-to-1 proxy score: rank AUC distance from 0.5, or |Spearman correlation|.

        Text columns and multiclass targets get 1.0, so they always go to the tree check.
        """
        if x.shape[1] == 1:
            return 1.0
        values = x[:, 0]
        if task == "binary":
            positive = y == np.unique(y)[-1]
            return abs(roc_auc_score(positive, values) - 0.5) * 2
        if task == "regression":
            correlation = pd.Series(values).corr(pd.Series(y.astype(float)), method="spearman")
            return 0.0 if np.isnan(correlation) else abs(correlation)
        return 1.0

    def scores(self, state: AuditState) -> dict:
        """Score each feature alone; return the scores, the full-model score and the flagged columns."""
        check = alone_check(state, self, self.max_rows)
        if check is None:
            return {"scores": {}, "full": None, "flagged": [], "metric": None, "screened_out": [],
                    "top_features": {}, "strong_alone": []}
        rows, y, task, seed = check.rows, check.y, check.task, check.seed
        scoring, cv, groups = check.scoring, check.cv, check.groups
        threshold = self.r2_threshold if task == "regression" else self.auc_threshold

        encoded = {col: encode_alone(state.data[col].iloc[rows]) for col in state.feature_columns
                   if col not in self.exclude}
        to_check = list(encoded)
        if len(to_check) > self.max_tree_features:
            quick = {col: self.quick_score(X, y, task) for col, X in encoded.items()}
            to_check = sorted(quick, key=quick.get, reverse=True)[:self.max_tree_features]

        per_feature = {}
        for col in to_check:
            per_feature[col] = check.score(encoded[col])

        full = None
        if self.check_full_model and state.feature_columns:
            X = prepare_features(state.data[state.feature_columns].iloc[rows])
            model = build_pipeline(X, task, seed=seed)
            full = float(np.mean(cross_val_score(model, X, y, groups=groups, cv=cv, scoring=scoring)))

        flagged, strong_alone = [], []
        strong_model = full is not None and full >= self.min_full
        for col, score in per_feature.items():
            # regression: a column that explains this much alone is compared with the full model too
            alone = (task == "regression" and full is not None and self.alone_min is not None
                     and score >= self.alone_min)
            near_full = (strong_model or alone) and score >= self.relative * full
            dominant = (strong_model or alone) and skill(score, task) >= self.dominance * skill(full, task)
            if score >= threshold or near_full or dominant:
                flagged.append(col)
                if score < threshold and not strong_model:
                    strong_alone.append(col)
        screened_out = [col for col in encoded if col not in per_feature]
        top = sorted(per_feature.items(), key=lambda item: -item[1])[:3]
        return {"scores": per_feature, "full": full, "flagged": flagged, "metric": scoring,
                "screened_out": screened_out, "top_features": dict(top), "strong_alone": strong_alone}

    def detect(self, state: AuditState) -> Finding:
        result = self.scores(state)
        flagged = result["flagged"]
        if not flagged:
            message = "No single feature predicts the target suspiciously well."
            if result.get("top_features") and result["full"] is not None:
                best, score = next(iter(result["top_features"].items()))
                message += f" Best single feature: '{best}' ({score:.3f}; full model {result['full']:.3f})."
            return self._no_leak(message, **result)
        names = ", ".join(f"'{c}'" for c in flagged)
        message = f"{len(flagged)} feature(s) predict the target almost on their own: {names}. Check whether each one is available at prediction time before dropping it."
        for col in result.get("strong_alone", []):
            message += (f" '{col}' alone ({score_words(result['metric'], result['scores'][col])}) does as well as all "
                        f"the features together ({score_words(result['metric'], result['full'])}): the others add "
                        f"next to nothing to it.")
        return Finding(self.leak_type, True, len(flagged), 0.0, message, result)

def score_words(scoring: str, score: float) -> str:
    return f"{'R²' if scoring == 'r2' else 'AUC'} {score:.2f}"


class MissingnessProxyDetector(ColumnDropDetector):
    """Columns where the fact that a cell is empty predicts the target.

    A lab test ordered only when the disease is suspected is empty for most healthy
    patients: a model can read the outcome from the emptiness. For each feature with at
    least `min_cells` empty and `min_cells` filled training cells, the empty/filled flag
    is scored alone, like a target proxy. It is flagged at `auc_threshold` (or
    `r2_threshold` for a numeric target), far below the proxy thresholds, because a flag
    with two values cannot reach them. With more than two classes the flag is scored for
    each class against the rest and the best class counts: a value missing for one class
    only is a leak for that class, however many other classes there are. Emptiness can be
    legitimate (the value is missing for the same reason when the model is used), so the
    user confirms what to drop.
    """

    leak_type = "missingness_proxy"

    def __init__(self, auc_threshold: float = 0.75, r2_threshold: float = 0.25, min_cells: int = 20,
                 confirmed=None, max_rows: int = 20000) -> None:
        self.auc_threshold = auc_threshold
        self.r2_threshold = r2_threshold
        self.min_cells = min_cells
        self.confirmed = list(confirmed) if confirmed is not None else None
        self.max_rows = max_rows

    @staticmethod
    def profile(empty: np.ndarray, y: np.ndarray, task: str) -> dict:
        """Where the empty cells are: the share of empty cells per class, or the mean target with and without."""
        if task == "regression":
            y = y.astype(float)
            return {"mean_target_when_empty": float(y[empty].mean()), "mean_target_when_filled": float(y[~empty].mean())}
        return {"empty_share_by_class": {str(c): float(empty[y == c].mean()) for c in pd.unique(y)}}

    def scores(self, state: AuditState) -> dict:
        check = alone_check(state, self, self.max_rows)
        if check is None:
            return {"scores": {}, "flagged": [], "metric": None, "profiles": {}}
        threshold = self.r2_threshold if check.task == "regression" else self.auc_threshold
        scores, profiles = {}, {}
        for col in state.feature_columns:
            if col in self.exclude:
                continue
            empty = state.data[col].isna().to_numpy()[check.rows]
            if empty.sum() < self.min_cells or (~empty).sum() < self.min_cells:
                continue
            flag = empty.reshape(-1, 1).astype(float)
            if check.task == "multiclass":
                scores[col] = max(check.score(flag, check.y == c, scoring="roc_auc") for c in pd.unique(check.y))
            else:
                scores[col] = check.score(flag)
            profiles[col] = self.profile(empty, check.y, check.task)
        flagged = [col for col, score in scores.items() if score >= threshold]
        metric = "roc_auc, best class against the rest" if check.task == "multiclass" else check.scoring
        return {"scores": scores, "flagged": flagged, "metric": metric, "threshold": threshold, "profiles": profiles}

    @staticmethod
    def describe(col: str, profile: dict) -> str:
        by_class = profile.get("empty_share_by_class")
        if by_class is None:
            return (f"'{col}' (mean target {profile['mean_target_when_empty']:.3g} when empty, "
                    f"{profile['mean_target_when_filled']:.3g} when filled)")
        shares = sorted(by_class.items(), key=lambda item: -item[1])
        parts = ", ".join(f"{share:.0%} of class {name}" for name, share in (shares[0], shares[-1]))
        return f"'{col}' (empty for {parts})"

    def detect(self, state: AuditState) -> Finding:
        result = self.scores(state)
        flagged = result["flagged"]
        if not flagged:
            return self._no_leak("No column's empty cells predict the target.", **result)
        names = "; ".join(self.describe(col, result["profiles"][col]) for col in flagged)
        message = (f"In {len(flagged)} column(s), whether a cell is empty predicts the target: {names}. "
                   "Check whether the value is missing for the same reason when the model is used, before dropping it.")
        return Finding(self.leak_type, True, len(flagged), 0.0, message, result)


def id_like(series: pd.Series, min_distinct: float = 0.95) -> bool:
    """Whether a column looks like a record identifier and not like a measurement.

    Nearly every value is different, and the values are text or whole numbers. Whole
    numbers must also be dense (few gaps, like 1..n) or follow the file's order, which
    record numbers do and measurements such as an income do not.
    """
    values = series.dropna()
    if len(values) < 2 or values.nunique() < min_distinct * len(values):
        return False
    if pd.api.types.is_bool_dtype(values) or pd.api.types.is_datetime64_any_dtype(values):
        return False
    if not pd.api.types.is_numeric_dtype(values):
        return True
    numbers = values.to_numpy(dtype=float)
    if not np.all(numbers == np.round(numbers)):
        return False
    dense = numbers.max() - numbers.min() + 1 <= 2 * len(np.unique(numbers))
    steps = np.diff(numbers)
    return bool(dense or np.all(steps > 0) or np.all(steps < 0))


class IdLeakageDetector(ColumnDropDetector):
    """Record identifiers that predict the target.

    An identifier should carry no information. When case files are numbered before
    control files, or a sample name starts with its class, a model can read the outcome
    from it. Each ID-like feature (see `id_like`) is scored alone, like a target proxy,
    and flagged when it reaches `auc_threshold` (or `r2_threshold`) and beats every one
    of `n_shuffles` runs with the target shuffled. The bar is low on purpose: any real
    skill is suspicious for an ID.

    The column marked as the row ID is not a model input here, so it is never a leak in
    LeakDeflator's own model. It is still scored, and the finding says so when it
    predicts the target, because a model that used it would be inflated.
    """

    leak_type = "id_leakage"

    def __init__(self, auc_threshold: float = 0.60, r2_threshold: float = 0.10, n_shuffles: int = 20,
                 confirmed=None, max_rows: int = 20000) -> None:
        self.auc_threshold = auc_threshold
        self.r2_threshold = r2_threshold
        self.n_shuffles = n_shuffles
        self.confirmed = list(confirmed) if confirmed is not None else None
        self.max_rows = max_rows

    def predicts_target(self, check: AloneCheck, X: np.ndarray, score: float, state: AuditState) -> bool:
        threshold = self.r2_threshold if check.task == "regression" else self.auc_threshold
        if not score >= threshold:
            return False
        rng = state.rng(STREAM_DETECT)
        shuffled = [check.score(X, rng.permutation(check.y)) for _ in range(self.n_shuffles)]
        return score > max(shuffled)

    def scores(self, state: AuditState) -> dict:
        check = alone_check(state, self, self.max_rows)
        empty = {"scores": {}, "flagged": [], "candidates": [], "metric": None, "marked_id": None}
        if check is None:
            return empty
        candidates = [col for col in state.feature_columns if col not in self.exclude and id_like(state.data[col])]
        scores, flagged = {}, []
        for col in candidates:
            X = encode_alone(state.data[col].iloc[check.rows])
            scores[col] = check.score(X)
            if self.predicts_target(check, X, scores[col], state):
                flagged.append(col)
        marked = None
        if state.id_col:
            X = encode_alone(state.data[state.id_col].iloc[check.rows])
            score = check.score(X)
            marked = {"column": state.id_col, "score": score,
                      "predicts_target": self.predicts_target(check, X, score, state)}
        return {"scores": scores, "flagged": flagged, "candidates": candidates, "metric": check.scoring,
                "marked_id": marked}

    def detect(self, state: AuditState) -> Finding:
        result = self.scores(state)
        flagged, marked = result["flagged"], result["marked_id"]
        note = ""
        if marked and marked["predicts_target"]:
            note = (f" The row-ID column '{marked['column']}' predicts the target "
                    f"({score_words(result['metric'], marked['score'])}). LeakDeflator's model does not use it; "
                    "a model that used it would be inflated.")
        if not flagged:
            return self._no_leak("No identifier column used as a feature predicts the target." + note, **result)
        names = ", ".join(f"'{col}' ({score_words(result['metric'], result['scores'][col])})" for col in flagged)
        message = (f"{len(flagged)} identifier column(s) predict the target: {names}. An identifier should carry "
                   "no information about the outcome; drop it unless you can explain why it does." + note)
        return Finding(self.leak_type, True, len(flagged), 0.0, message, result)


class TargetEncodingDetector(Detector):
    """Target encoding (the mean target per category) computed with the test rows included.

    Rows of one category share one encoded value, so the feature's own values give the
    groups back. The fingerprint: group the rows by the feature's value; if each group's
    mean target over ALL rows equals that value, the encoding used the test rows, and
    every test row's feature contains its own label. If the means over TRAINING rows
    equal it, the encoding was built correctly. Only groups where the target varies are
    compared, so a plain copy of the target (a proxy) is not taken for an encoding. The
    comparison allows for the precision the file was saved with.

    A feature the target simply follows (last year's count, a calibrated risk score) also
    matches its group means, but it matches them with or without the test rows. So three
    things are asked: the all-rows means reproduce at least `min_match` of the rows; at
    least `min_groups` groups are reproduced, so one large group cannot carry the match;
    and of those groups, the training-rows means reproduce fewer than `max_other_match`,
    so the test labels must have changed the column. That last share is counted in groups
    because averages of a 0/1 target are simple fractions, and a large group can equal its
    training mean by coincidence. The same rule, turned round, recognises an encoding
    built correctly.

    The fix rebuilds the column from training rows: test rows get their category's
    training mean, training rows an out-of-fold value. That needs the category column,
    which is searched among the other columns. When the file no longer has it, the
    categories cannot be recovered (grouping by the leaked value would keep the leak),
    so the column is dropped and the corrected score is a lower bound.

    Smoothed, leave-one-out and ordered encodings do not match this fingerprint.
    """

    leak_type = "target_encoding"
    kind = "feature_fix"
    supports_filter = False

    def __init__(self, min_match: float = 0.95, max_other_match: float = 0.5, min_groups: int = 5,
                 n_folds: int = 5) -> None:
        self.min_match = min_match
        self.max_other_match = max_other_match
        self.min_groups = min_groups
        self.n_folds = n_folds
        self.columns: dict | None = None

    def targets(self, state: AuditState) -> dict:
        """What an encoding could average: the numeric target, or one 0/1 flag per class."""
        y = state.data[state.target]
        if self.task_of(y.to_numpy()[state.train_idx]) == "regression":
            return {None: y.to_numpy(dtype=float)}
        return {c: (y == c).to_numpy(dtype=float) for c in pd.unique(y.dropna())}

    @staticmethod
    def group_means(codes: np.ndarray, t: np.ndarray, rows: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Mean of `t` per group over `rows` (NaN where a group has none of them), and the group sizes."""
        counts = np.bincount(codes[rows], minlength=n)
        sums = np.bincount(codes[rows], weights=t[rows], minlength=n)
        with np.errstate(invalid="ignore", divide="ignore"):
            return sums / counts, counts

    def fingerprint(self, f: np.ndarray, t: np.ndarray, state: AuditState, tol: float) -> dict | None:
        """How well `f` matches the group means of `t` over all rows and over training rows."""
        rows = np.concatenate([state.train_idx, state.test_idx])
        rows = rows[np.isfinite(f[rows]) & np.isfinite(t[rows])]
        train = rows[np.isin(rows, state.train_idx)]
        codes = np.full(len(f), -1)
        codes[rows], uniques = pd.factorize(f[rows])
        n = len(uniques)
        if n < self.min_groups or n == len(rows) or len(train) == 0:
            return None

        low = np.full(n, np.inf)
        high = np.full(n, -np.inf)
        np.minimum.at(low, codes[rows], t[rows])
        np.maximum.at(high, codes[rows], t[rows])
        varies = high > low
        if varies.sum() < self.min_groups:
            return None

        all_mean, counts = self.group_means(codes, t, rows, n)
        train_mean, train_count = self.group_means(codes, t, train, n)
        prior = t[train].mean()
        with np.errstate(invalid="ignore"):
            by_all = varies & (np.abs(uniques - all_mean) <= tol)
            by_train = varies & (((train_count > 0) & (np.abs(uniques - train_mean) <= tol))
                                 | (np.abs(uniques - prior) <= tol))
        size = counts[varies].sum()

        def among(matched: np.ndarray, other: np.ndarray) -> float:
            return float(other[matched].mean()) if matched.any() else 1.0

        return {"match_all_rows": float(counts[by_all].sum() / size),
                "match_training_rows": float(counts[by_train].sum() / size),
                "groups_matching_all_rows": int(by_all.sum()), "groups_matching_training_rows": int(by_train.sum()),
                "training_match_among_all": among(by_all, by_train), "all_match_among_training": among(by_train, by_all),
                "n_groups": int(n)}

    def source_column(self, col: str, f: np.ndarray, t: np.ndarray, state: AuditState, tol: float) -> str | None:
        """The category column the encoding was computed from, if the file still has it."""
        rows = np.concatenate([state.train_idx, state.test_idx])
        rows = rows[np.isfinite(f[rows])]
        for other in state.data.columns:
            if other in (col, state.target):
                continue
            values = state.data[other]
            if pd.api.types.is_float_dtype(values) and not np.all(values.dropna() == values.dropna().round()):
                continue
            codes, uniques = pd.factorize(values)
            if len(uniques) < self.min_groups or len(uniques) > len(rows) // 2 or (codes[rows] < 0).any():
                continue
            means, _ = self.group_means(codes, t, rows, len(uniques))
            if np.mean(np.abs(f[rows] - means[codes[rows]]) <= tol) >= self.min_match:
                return other
        return None

    def find(self, state: AuditState) -> tuple[dict, list[str]]:
        """The columns encoded with all rows (with their details), and those encoded correctly."""
        leaky, correct = {}, []
        targets = self.targets(state)
        for col in state.feature_columns:
            values = state.data[col]
            if not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values):
                continue
            f = values.to_numpy(dtype=float)
            tol = 0.5 * column_quanta(f.reshape(-1, 1))[0] + 1e-9
            for encoded_class, t in targets.items():
                result = self.fingerprint(f, t, state, tol)
                if result is None:
                    continue
                if (result["match_all_rows"] >= self.min_match
                        and result["groups_matching_all_rows"] >= self.min_groups
                        and result["training_match_among_all"] < self.max_other_match):
                    result["encodes"] = encoded_class
                    result["source"] = self.source_column(col, f, t, state, tol)
                    leaky[col] = result
                    break
                if (result["match_training_rows"] >= self.min_match
                        and result["groups_matching_training_rows"] >= self.min_groups
                        and result["all_match_among_training"] < self.max_other_match):
                    correct.append(col)
                    break
        return leaky, correct

    def detect(self, state: AuditState) -> Finding:
        leaky, correct = self.find(state)
        self.columns = leaky
        details = {"columns": leaky, "built_correctly": correct, "flagged": list(leaky)}
        if not leaky:
            message = "No feature is a target encoding computed with the test rows."
            if correct:
                names = ", ".join(f"'{c}'" for c in correct)
                message += f" {names}: a target encoding built from training rows only, so no test label is in it."
            return self._no_leak(message, **details)
        names = ", ".join(f"'{c}'" for c in leaky)
        rebuilt = [c for c, d in leaky.items() if d["source"]]
        dropped = [c for c, d in leaky.items() if not d["source"]]
        message = (f"{len(leaky)} column(s) hold the average target per category, computed with the test rows "
                   f"included: {names}. Every test row's value contains its own label.")
        if rebuilt:
            pairs = ", ".join(f"'{c}' from '{leaky[c]['source']}'" for c in rebuilt)
            message += f" The fix rebuilds {pairs}, using training rows only."
        if dropped:
            names = ", ".join(f"'{c}'" for c in dropped)
            message += (f" The category column behind {names} is not in the file, so the fix drops the column; "
                        "add the category column for a closer estimate.")
        return Finding(self.leak_type, True, len(leaky), 0.0, message, details)

    def rebuild(self, state: AuditState, source: str, t: np.ndarray) -> np.ndarray:
        """The encoding from training rows only: training means for test rows, out-of-fold values for training rows."""
        codes, uniques = pd.factorize(state.data[source])
        n = len(uniques)
        train, test = state.train_idx, state.test_idx
        counts = np.bincount(codes[train], minlength=n).astype(float)
        sums = np.bincount(codes[train], weights=t[train], minlength=n)

        def encode(rows, counts, sums):
            prior = sums.sum() / counts.sum()
            with np.errstate(invalid="ignore", divide="ignore"):
                means = sums / counts
            return np.where(counts[codes[rows]] > 0, means[codes[rows]], prior)

        values = np.full(len(state.data), np.nan)
        values[test] = encode(test, counts, sums)
        folds = KFold(n_splits=min(self.n_folds, len(train)), shuffle=True, random_state=state.child_seed(STREAM_DETECT))
        for _, held in folds.split(train):
            rows = train[held]
            values[rows] = encode(rows, counts - np.bincount(codes[rows], minlength=n),
                                  sums - np.bincount(codes[rows], weights=t[rows], minlength=n))
        return values

    def fix(self, state: AuditState) -> AuditState:
        columns = self.columns if self.columns is not None else self.find(state)[0]
        targets = self.targets(state)
        for col, info in columns.items():
            if col not in state.data.columns:
                continue
            if info["source"] and info["source"] in state.data.columns:
                rebuilt = self.rebuild(state, info["source"], targets[info["encodes"]])
                outside = np.setdiff1d(np.arange(len(state.data)), np.concatenate([state.train_idx, state.test_idx]))
                rebuilt[outside] = state.data[col].to_numpy(dtype=float)[outside]
                state = state.with_column(col, rebuilt)
            else:
                state = state.without_features([col])
        return state


def column_quanta(values: np.ndarray, max_decimals: int = 12, sample: int = 5000) -> np.ndarray:
    """The smallest step each column is stored with: 10 ** -d, d = most decimals any value uses.

    A file saved with 2 decimals gives 0.01. Full-precision floats give 10 ** -max_decimals.
    """
    quanta = np.empty(values.shape[1])
    for j in range(values.shape[1]):
        v = values[:, j]
        v = v[np.isfinite(v)]
        if len(v) > sample:
            v = v[:: len(v) // sample + 1]
        decimals = max_decimals
        tol = 1e-11 * np.maximum(1.0, np.abs(v))
        for d in range(max_decimals + 1):
            if np.all(np.abs(v - np.round(v, d)) <= tol):
                decimals = d
                break
        quanta[j] = 10.0 ** -decimals
    return quanta


class OversamplingDetector(Detector):
    """Synthetic rows from oversampling (such as SMOTE) applied before the split.

    SMOTE builds each synthetic row on the straight line between a real row and one of
    its nearest neighbours of the same class. Real data almost never does this, so such
    rows can be found from the data alone:

    1. Precision: each column's stored step (0.01 for two decimals) sets how far a row may
       sit from the line and still count, so rounded files are handled.
    2. Parent search: for each row, its nearest rows are candidate first parents, and their
       nearest rows candidate second parents, as SMOTE builds them. Later passes drop the
       rows already found and look further, to uncover parents hidden by crowds of
       synthetic rows.
    3. Decision: real rows also line up by chance, especially in coarse data (iris has one
       decimal). A class counts as oversampled only when its hits are far above two chance
       baselines (the least affected class, and the same class with its columns shuffled),
       by a one-sided binomial test.

    The leak is synthetic rows that cross the split. Synthetic rows whose parents are all
    training rows come from oversampling after the split, which is correct and not flagged.
    The fix removes every synthetic row and re-applies oversampling to the training rows
    only; without retraining, the synthetic test rows and the test rows that are parents of
    synthetic training rows are removed instead.
    """

    leak_type = "oversampling"
    kind = "train_filter"

    def __init__(self, n_candidates: int = 20, n_partners: int = 10, max_rows: int = 50000,
                 alpha: float = 0.001, min_hits: int = 10, chance_floor: float = 0.001,
                 max_chance: float = 0.05, min_leak_rows: int = 3, allow_extrapolation: bool = False,
                 max_passes: int = 5) -> None:
        self.n_candidates = n_candidates
        self.max_passes = max_passes
        self.n_partners = n_partners
        self.max_rows = max_rows
        self.alpha = alpha
        self.min_hits = min_hits
        self.chance_floor = chance_floor
        self.max_chance = max_chance
        self.min_leak_rows = min_leak_rows
        self.allow_extrapolation = allow_extrapolation
        self._cache = {}

    def _numeric(self, state: AuditState) -> list[str]:
        frame = state.data[state.feature_columns].select_dtypes(include="number")
        return [c for c in frame.columns if frame[c].nunique() > 10]

    # --- geometry ------------------------------------------------------------------------

    def _pass(self, Z: np.ndarray, tol: np.ndarray, long_min: np.ndarray, rows: np.ndarray,
              pool: np.ndarray, n_partners: int) -> tuple[np.ndarray, np.ndarray]:
        """Test each of `rows` against pairs of `pool` rows. Returns hits and parents (data row indices).

        A cheap screen comes first: if x lies within the tolerance of the line through a and b,
        the detour |x-a| + |x-b| - |a-b| (or |x-a| + |a-b| - |x-b| beyond a) is at most twice
        the length of the tolerance vector. Only pairs that pass the screen get the exact
        per-column test, so the result is the same as testing every pair.
        """
        found = np.zeros(len(rows), dtype=bool)
        parents = np.full((len(rows), 2), -1)
        if len(pool) < 3 or len(rows) == 0:
            return found, parents
        k1 = min(self.n_candidates, len(pool) - 1)
        k2 = min(n_partners, len(pool) - 1)
        Zp = Z[pool]
        index = NearestNeighbors().fit(Zp)
        same = rows is pool or (len(rows) == len(pool) and np.array_equal(rows, pool))
        if same:
            near = index.kneighbors(Zp, n_neighbors=max(k1, k2) + 1, return_distance=False)
            cand, partners = near[:, :k1 + 1], near[:, 1:k2 + 1]
        else:
            cand = index.kneighbors(Z[rows], n_neighbors=k1 + 1, return_distance=False)
            partners = index.kneighbors(Zp, n_neighbors=k2 + 1, return_distance=False)[:, 1:]
        position = {row: i for i, row in enumerate(pool)}
        own_all = np.array([position.get(r, -1) for r in rows])
        partner_length = np.sqrt(((Zp[partners] - Zp[:, None, :]) ** 2).sum(axis=2))   # |a-b|
        screen = 2.0 * np.sqrt((tol ** 2).sum()) + 1e-9
        t_low = -1.0 if self.allow_extrapolation else 0.01
        d = Z.shape[1]
        chunk = max(1, int(2e6 // (k1 * k2 * max(d, 1))))
        for start in range(0, len(rows), chunk):
            block = np.arange(start, min(start + chunk, len(rows)))
            own = own_all[block]
            a_idx = cand[block]
            # drop the row itself from its own candidates, keep k1 of them
            keep = a_idx != own[:, None]
            if keep.all(axis=1).any():
                a_idx = np.array([row[mask][:k1] for row, mask in zip(a_idx, keep)])
            else:
                a_idx = a_idx[keep].reshape(len(block), -1)[:, :k1]
            b_idx = partners[a_idx]                                   # (c, k1, k2)
            x = Z[rows[block]]
            xa = np.sqrt(((Zp[a_idx] - x[:, None, :]) ** 2).sum(axis=2))          # (c, k1)
            diff = Zp[b_idx]
            diff -= x[:, None, None, :]
            xb = np.sqrt(np.einsum("ckpd,ckpd->ckp", diff, diff))                 # (c, k1, k2)
            ab = partner_length[a_idx]
            detour = xa[..., None] + xb - ab
            if self.allow_extrapolation:
                detour = np.minimum(detour, xa[..., None] + ab - xb)
            ci, ki, pi = np.nonzero((detour <= screen) & (b_idx != own[:, None, None]))
            if len(ci) == 0:
                continue
            xs = x[ci]
            a = Zp[a_idx[ci, ki]]
            direction = Zp[b_idx[ci, ki, pi]] - a
            length2 = (direction ** 2).sum(axis=1)
            t = ((xs - a) * direction).sum(axis=1) / np.where(length2 > 0, length2, 1.0)
            worst = (np.abs(xs - a - t[:, None] * direction) / tol).max(axis=1)
            long_enough = (np.abs(direction) >= long_min).sum(axis=1) >= 2
            in_range = (t >= t_low) & (t <= 0.99) & ~((t > -0.01) & (t < 0.01))
            ok = (worst <= 1.0) & long_enough & in_range & (length2 > 0)
            if not ok.any():
                continue
            ci, ki, pi, worst = ci[ok], ki[ok], pi[ok], worst[ok]
            order = np.lexsort((worst, ci))            # best (smallest worst ratio) first per row
            first = np.r_[True, ci[order][1:] != ci[order][:-1]]
            pick = order[first]
            rows_hit = block[ci[pick]]
            found[rows_hit] = True
            parents[rows_hit, 0] = pool[a_idx[ci[pick], ki[pick]]]
            parents[rows_hit, 1] = pool[b_idx[ci[pick], ki[pick], pi[pick]]]
        return found, parents

    def _search(self, Z, tol, long_min, members):
        """Hits and parents for every member of one class.

        The first pass checks each candidate parent's nearest rows as second parents.
        Synthetic rows crowd around their parents and push the second parent down that
        list, so later passes drop the rows already found and look twice as far, until
        nothing new is found (at most `max_passes` passes). Crowding needs many synthetic
        rows, so later passes run only when the first found at least `min_hits` rows.
        """
        found = np.zeros(len(members), dtype=bool)
        parents = np.full((len(members), 2), -1)
        for step in range(self.max_passes):
            if step and (found.sum() < self.min_hits or (~found).sum() < 3):
                break
            idx = np.flatnonzero(~found)
            rest = members[idx]
            new, new_parents = self._pass(Z, tol, long_min, rest, rest, self.n_partners * 2 ** step)
            if step and not new.any():
                break
            found[idx] = new
            parents[idx] = np.where(new[:, None], new_parents, parents[idx])
        return found, parents

    # --- scan ----------------------------------------------------------------------------

    def _detect_synthetic(self, state: AuditState) -> dict:
        """Which rows look synthetic, whatever the split. Cached per data and row set."""
        rows = np.sort(np.concatenate([state.train_idx, state.test_idx]))
        key = (id(state.data), len(rows), int(rows.sum()))
        cached = self._cache.get(key)
        if cached is not None and cached[0] is state.data:
            return cached[1]

        y = state.data[state.target]
        numeric = self._numeric(state)
        if self.task_of(y.iloc[rows]) == "regression":
            result = {"status": "not_applicable", "reason": "regression"}
        elif len(numeric) < 2:
            result = {"status": "cannot_assess", "reason": "fewer than 2 informative numeric columns"}
        elif len(rows) > self.max_rows:
            result = {"status": "cannot_assess", "reason": f"more than {self.max_rows} rows"}
        else:
            result = self._scan_classes(state, rows, numeric)
        self._cache[key] = (state.data, result)
        return result

    def _scan_classes(self, state: AuditState, rows: np.ndarray, numeric: list[str]) -> dict:
        from scipy.stats import binomtest

        values = state.data[numeric].to_numpy(dtype=float)
        quanta = column_quanta(values[rows])
        mean = np.nanmean(values[rows], axis=0)
        std = np.nanstd(values[rows], axis=0)
        std[std == 0] = 1.0
        Z = np.nan_to_num((values - mean) / std)
        tol = quanta / std * 1.0001 + 1e-9
        long_min = 10 * quanta / std
        labels = state.data[state.target].astype(str).to_numpy()
        rng = state.rng(STREAM_DETECT)

        per_class, shuffled_rate = {}, {}
        for label in np.unique(labels[rows]):
            members = rows[labels[rows] == label]
            per_class[label] = (members, *self._search(Z, tol, long_min, members))
            # chance baseline: the same class with each column shuffled independently
            Zs = Z.copy()
            for j in range(Z.shape[1]):
                Zs[members, j] = Z[members, j][rng.permutation(len(members))]
            shuffled_rate[label] = float(self._search(Zs, tol, long_min, members)[0].mean())

        rates = {label: float(found.mean()) for label, (_, found, _) in per_class.items()}
        control = min(rates, key=rates.get)
        tested = [label for label in per_class if label != control]
        chance = {label: max(rates[control], shuffled_rate[label]) + self.chance_floor for label in per_class}
        p_values, flagged = {}, []
        for label in tested:
            members, found, _ = per_class[label]
            hits = int(found.sum())
            p = binomtest(hits, len(members), min(chance[label], 1.0), alternative="greater").pvalue
            p_values[label] = float(p)
            if hits >= self.min_hits and p < self.alpha / max(len(tested), 1):
                flagged.append(label)

        decimals = int(round(-np.log10(quanta.max())))
        base = {"columns": numeric, "decimals": decimals, "hit_rates": rates, "chance_rates": chance,
                "p_values": p_values, "control_class": control,
                "chance_hits": int(sum(per_class[c][1].sum() for c in per_class if c not in flagged))}
        if not flagged:
            if all(chance[label] > self.max_chance for label in tested) and tested:
                return {**base, "status": "cannot_assess",
                        "reason": f"values are too coarse (about {decimals} decimals) to separate "
                                  "synthetic rows from chance"}
            return {**base, "status": "clean"}
        synthetic = np.concatenate([per_class[c][0][per_class[c][1]] for c in flagged])
        parents = np.concatenate([per_class[c][2][per_class[c][1]] for c in flagged])
        order = np.argsort(synthetic)
        return {**base, "status": "synthetic", "flagged_classes": flagged,
                "synthetic_rows": synthetic[order], "parents": parents[order]}

    def scan(self, state: AuditState) -> dict:
        """Synthetic rows and, for this split, which of them cross it."""
        found = self._detect_synthetic(state)
        if found["status"] != "synthetic":
            return found
        synthetic, parents = found["synthetic_rows"], found["parents"]
        in_train = np.isin(synthetic, state.train_idx)
        in_test = np.isin(synthetic, state.test_idx)
        parent_in_test = np.isin(parents, state.test_idx).any(axis=1)
        parent_in_train = np.isin(parents, state.train_idx).any(axis=1)
        leaking_train = synthetic[in_train & parent_in_test]
        test_parents = np.unique(parents[in_train & parent_in_test])
        test_parents = test_parents[np.isin(test_parents, state.test_idx)]
        synthetic_test = synthetic[in_test]
        return {**found, "leaking_train_rows": leaking_train,
                "leaking_test_rows": synthetic[in_test & parent_in_train],
                "synthetic_test_rows": synthetic_test,
                "test_parents_of_training_rows": test_parents,
                "leak": len(leaking_train) + len(synthetic_test) >= self.min_leak_rows}

    def detect(self, state: AuditState) -> Finding:
        result = self.scan(state)
        status = result["status"]
        details = {k: v for k, v in result.items() if k != "leak"}
        if status == "not_applicable":
            return self._no_leak("Not checked: oversampling only applies to classification.", **details)
        if status == "cannot_assess":
            return self._no_leak(f"Cannot assess oversampling: {result['reason']}.", **details)
        if status == "clean":
            message = "No sign of oversampling before the split."
            if result["chance_hits"]:
                message += (f" {result['chance_hits']} rows line up with two others by chance, as expected "
                            f"for data stored with about {result['decimals']} decimals.")
            return self._no_leak(message, **details)
        n_synthetic = len(result["synthetic_rows"])
        if not result["leak"]:
            return self._no_leak(f"{n_synthetic} training rows look synthetic, with all parents in training: "
                                 "consistent with oversampling after the split, which is correct.", **details)
        details["status"] = "detected"
        affected = np.union1d(result["synthetic_test_rows"], result["test_parents_of_training_rows"])
        share = len(affected) / len(state.test_idx)
        message = (f"{n_synthetic} rows look like SMOTE-style synthetic rows: "
                   f"{len(result['leaking_train_rows'])} training rows were made from test rows, and "
                   f"{len(result['synthetic_test_rows'])} test rows are synthetic. {len(affected)} test rows "
                   f"({share:.1%}) are affected.")
        return Finding(self.leak_type, True, len(affected), share, message, details)

    def resample_targets(self, state: AuditState, flagged) -> dict:
        """Each flagged class's size relative to the largest class in the leaky training set."""
        labels = state.data[state.target].astype(str).to_numpy()[state.train_idx]
        counts = pd.Series(labels).value_counts()
        largest = counts.max()
        return {label: float(counts.get(label, 0) / largest) for label in flagged}

    def fix(self, state: AuditState) -> AuditState:
        """Remove every synthetic row, then re-apply oversampling to the training rows only."""
        result = self.scan(state)
        if result["status"] != "synthetic" or not result["leak"]:
            return state
        synthetic = result["synthetic_rows"]
        targets = self.resample_targets(state, result["flagged_classes"])
        fixed = state.with_split(np.setdiff1d(state.train_idx, synthetic), np.setdiff1d(state.test_idx, synthetic))
        return replace(fixed, resample={"method": "smote", "k": 5, "targets": targets})

    def filter(self, state: AuditState) -> AuditState:
        """Without retraining: drop synthetic test rows and test rows that parented training rows."""
        result = self.scan(state)
        if result["status"] != "synthetic" or not result["leak"]:
            return state
        return drop_test_rows(state, np.union1d(result["synthetic_test_rows"],
                                                result["test_parents_of_training_rows"]))


def batch_confounding(state: AuditState, batch_col: str) -> Finding:
    """Check whether batches (sites, plates, studies) are unevenly spread over train and test.

    Uses a chi-square test and Cramér's V. This is reported only; it is not a fix.
    """
    rows = np.concatenate([state.train_idx, state.test_idx])
    split = np.array(["train"] * len(state.train_idx) + ["test"] * len(state.test_idx))
    batches = state.data[batch_col].astype(str).to_numpy()[rows]
    table = pd.crosstab(split, batches)
    if table.shape[1] < 2:
        return Finding("batch_confounding", False, 0, 0.0, f"'{batch_col}' has a single value.",
                       {"batch_col": batch_col})

    chi2, p_value, _, _ = chi2_contingency(table)
    cramers_v = float(np.sqrt(chi2 / (table.to_numpy().sum() * (min(table.shape) - 1))))
    test_only = [b for b in table.columns if table.loc["train", b] == 0]
    details = {"batch_col": batch_col, "p_value": float(p_value), "cramers_v": cramers_v,
               "test_only_batches": test_only}
    if p_value < 0.05 and cramers_v >= 0.1:
        message = (f"Train and test have different mixes of '{batch_col}' "
                   f"(Cramér's V {cramers_v:.2f}, p = {p_value:.3g}).")
        if test_only:
            message += f" {len(test_only)} value(s) appear only in test."
        return Finding("batch_confounding", True, len(test_only), 0.0, message, details)
    return Finding("batch_confounding", False, 0, 0.0,
                   f"'{batch_col}' is spread evenly over train and test (Cramér's V {cramers_v:.2f}).", details)


def suggest_group_columns(data: pd.DataFrame, target: str, max_suggestions: int = 3) -> list[str]:
    """Guess which columns identify entities: non-float columns whose values repeat."""
    candidates = []
    for col in data.columns:
        if col == target or pd.api.types.is_float_dtype(data[col]):
            continue
        n_unique = data[col].nunique(dropna=True)
        if 2 <= n_unique <= len(data) / 2:
            candidates.append((n_unique, col))
    candidates.sort(reverse=True)
    return [col for _, col in candidates[:max_suggestions]]
