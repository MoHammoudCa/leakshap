from __future__ import annotations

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

from leakshap.core.errors import InputError
from leakshap.core.evaluate import build_pipeline, detect_task, prepare_features
from leakshap.core.findings import Finding
from leakshap.core.state import STREAM_DETECT, STREAM_SPLIT, AuditState


class Detector:
    """One leakage type.

    `kind` says what the fix does:
    "test_filter" removes test rows, "resplit" makes a new split, "feature_drop" removes
    columns, "train_filter" removes training rows. Only test filters work without retraining.
    """

    leak_type = ""
    kind = ""
    supports_filter = True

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

    def leaking_rows(self, state: AuditState) -> np.ndarray:
        frame = state.data[state.feature_columns]
        if self.normalise:
            frame = normalise(frame)
        hashes = row_hashes(frame)
        in_train = np.isin(hashes[state.test_idx], hashes[state.train_idx])
        return state.test_idx[in_train]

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
    """

    leak_type = "near_duplicates"
    kind = "test_filter"

    def __init__(self, ratio: float = 0.05, max_reference_rows: int = 5000) -> None:
        if not 0 < ratio < 1:
            raise ValueError("ratio must be between 0 and 1.")
        self.ratio = ratio
        self.max_reference_rows = max_reference_rows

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
        return float(self.ratio * np.median(distances))

    def _scan(self, state: AuditState) -> tuple[np.ndarray, float | None, list[str]]:
        numeric, text = self._columns(state)
        empty = np.array([], dtype=int)
        if not numeric or len(state.train_idx) < 3:
            return empty, None, numeric

        Z = self._standardise(state, numeric)
        threshold = self._threshold(state, Z)
        if threshold is None:
            return empty, None, numeric

        if text:
            blocks = row_hashes(normalise(state.data[text]))
        else:
            blocks = np.zeros(len(state.data), dtype=np.uint64)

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

    def leaking_rows(self, state: AuditState) -> np.ndarray:
        return self._scan(state)[0]

    def detect(self, state: AuditState) -> Finding:
        rows, threshold, numeric = self._scan(state)
        if not numeric:
            return self._no_leak("Skipped: there are no numeric feature columns to compare.")
        details = {"test_rows": rows, "threshold": threshold, "columns": numeric, "ratio": self.ratio}
        if len(rows) == 0:
            return self._no_leak("No test row is a near copy of a training row.", **details)
        return self._found(rows, state, "{n} test rows ({share:.1%}) are near copies of training rows.", **details)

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
        task = detect_task(state.data[state.target].iloc[rows])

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
        self._cache = {}

    def _candidates(self, state: AuditState) -> list[str]:
        candidates = []
        for col in state.feature_columns:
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
        cache_key = (id(state.data), state.seed)
        if cache_key in self._cache:
            return self._cache[cache_key]

        candidates = self._candidates(state)
        others = [c for c in state.feature_columns if c not in candidates]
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


def to_time(series: pd.Series) -> np.ndarray:
    """Read a time column as numbers (seconds for dates)."""
    if series.isna().any():
        raise InputError(f"The time column '{series.name}' has missing values.")
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        values = series.to_numpy(dtype=float)
    else:
        try:
            values = pd.to_datetime(series, errors="raise").astype("int64").to_numpy(dtype=float) / 1e9
        except (ValueError, TypeError) as exc:
            raise InputError(f"The time column '{series.name}' could not be read as dates or numbers.") from exc
    return values


class TemporalLeakageDetector(Detector):
    """Some test rows are older than some training rows, so the model learns from the future.

    The fix puts the newest rows in test. `gap` optionally drops training rows
    just before the cutoff (seconds for dates, column units for numbers).
    """

    leak_type = "temporal_leakage"
    kind = "resplit"

    def __init__(self, time_col: str | None = None, tolerance: float = 0.0, gap: float = 0.0) -> None:
        if not 0 <= tolerance < 1:
            raise ValueError("tolerance must be between 0 and 1.")
        self.time_col = time_col
        self.tolerance = tolerance
        self.gap = gap

    def _column(self, state: AuditState) -> str | None:
        return self.time_col or state.time_col

    def _early_test_rows(self, state: AuditState, t: np.ndarray) -> np.ndarray:
        latest_train = t[state.train_idx].max()
        return state.test_idx[t[state.test_idx] < latest_train]

    def detect(self, state: AuditState) -> Finding:
        col = self._column(state)
        if col is None:
            return self._no_leak("Skipped: no time column was chosen.")
        rows = self._early_test_rows(state, to_time(state.data[col]))
        if len(rows) / len(state.test_idx) <= self.tolerance:
            return self._no_leak(f"Every test row is at or after the latest training row in '{col}'.", time_col=col)
        message = f"{{n}} test rows ({{share:.1%}}) are older than some training rows in '{col}'."
        return self._found(rows, state, message, time_col=col, test_rows=rows)

    def fix(self, state: AuditState) -> AuditState:
        col = self._column(state)
        if col is None:
            return state
        t = to_time(state.data[col])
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
        return drop_test_rows(state, self._early_test_rows(state, to_time(state.data[col])))


def skill(score: float, task: str) -> float:
    """How far a score is above chance: (AUC - 0.5) / 0.5, or the R² itself."""
    return score if task == "regression" else (score - 0.5) / 0.5


class TargetProxyDetector(Detector):
    """Features that predict the target almost perfectly on their own.

    Each feature is scored alone with a small decision tree and 5-fold cross-validation,
    on training rows only. A feature is flagged when its score reaches the threshold, when
    it is nearly as good as the full model, or when it carries most of the full model's
    skill above chance (`dominance`; skill is (AUC - 0.5) / 0.5, or the R² itself). The
    last two rules apply only when the full model scores at least `min_full`, so the best
    feature of a weak model is not flagged. The user confirms which ones to drop.
    With many features, a quick rank-based screen picks the `max_tree_features` most
    suspicious ones for the tree check.
    """

    leak_type = "target_proxy"
    kind = "feature_drop"
    supports_filter = False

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
    ) -> None:
        self.auc_threshold = auc_threshold
        self.r2_threshold = r2_threshold
        self.relative = relative
        self.dominance = dominance
        self.min_full = min_full
        self.confirmed = list(confirmed) if confirmed is not None else None
        self.max_rows = max_rows
        self.check_full_model = check_full_model
        self.max_tree_features = max_tree_features

    @staticmethod
    def _encode(series: pd.Series) -> np.ndarray:
        """One feature as model input: numbers plus a missing flag, or text as category codes."""
        col = prepare_features(series.to_frame()).iloc[:, 0]
        if pd.api.types.is_numeric_dtype(col):
            values = col.to_numpy(dtype=float)
            missing = np.isnan(values)
            fill = np.nanmedian(values) if (~missing).any() else 0.0
            return np.column_stack([np.where(missing, fill, values), missing])
        codes = pd.Categorical(col.astype(str).where(col.notna(), "<missing>")).codes
        return codes.reshape(-1, 1).astype(float)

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
        rows = state.train_idx
        if len(rows) > self.max_rows:
            rows = np.sort(state.rng(STREAM_DETECT).choice(rows, size=self.max_rows, replace=False))
        y = state.data[state.target].to_numpy()[rows]
        task = detect_task(pd.Series(y))
        seed = state.child_seed(STREAM_DETECT)
        leaf = max(1, min(20, len(rows) // 20))
        groups = state.data[state.group_col].to_numpy()[rows] if state.group_col else None
        if groups is not None and len(np.unique(groups)) < 2:
            groups = None

        if task == "regression":
            cv = KFold(n_splits=min(5, len(rows)), shuffle=True, random_state=seed)
            scoring = "r2"
            tree = DecisionTreeRegressor(max_depth=4, min_samples_leaf=leaf, random_state=seed)
            threshold = self.r2_threshold
        else:
            smallest_class = int(pd.Series(y).value_counts().min())
            if smallest_class < 2:
                return {"scores": {}, "full": None, "flagged": [], "metric": None, "screened_out": []}
            cv = StratifiedKFold(n_splits=min(5, smallest_class), shuffle=True, random_state=seed)
            scoring = "roc_auc" if task == "binary" else "roc_auc_ovr"
            tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=leaf, random_state=seed)
            threshold = self.auc_threshold

        if groups is not None:
            n_splits = min(5, len(np.unique(groups)))
            if task == "regression":
                cv = GroupKFold(n_splits=n_splits)
            else:
                cv = StratifiedGroupKFold(n_splits=min(n_splits, smallest_class), shuffle=True, random_state=seed)

        encoded = {col: self._encode(state.data[col].iloc[rows]) for col in state.feature_columns}
        to_check = list(encoded)
        if len(to_check) > self.max_tree_features:
            quick = {col: self.quick_score(X, y, task) for col, X in encoded.items()}
            to_check = sorted(quick, key=quick.get, reverse=True)[:self.max_tree_features]

        per_feature = {}
        for col in to_check:
            per_feature[col] = float(np.mean(cross_val_score(tree, encoded[col], y, groups=groups, cv=cv, scoring=scoring)))

        full = None
        if self.check_full_model and state.feature_columns:
            X = prepare_features(state.data[state.feature_columns].iloc[rows])
            model = build_pipeline(X, task, seed=seed)
            full = float(np.mean(cross_val_score(model, X, y, groups=groups, cv=cv, scoring=scoring)))

        flagged = []
        strong_model = full is not None and full >= self.min_full
        for col, score in per_feature.items():
            near_full = strong_model and score >= self.relative * full
            dominant = strong_model and skill(score, task) >= self.dominance * skill(full, task)
            if score >= threshold or near_full or dominant:
                flagged.append(col)
        screened_out = [col for col in encoded if col not in per_feature]
        top = sorted(per_feature.items(), key=lambda item: -item[1])[:3]
        return {"scores": per_feature, "full": full, "flagged": flagged, "metric": scoring,
                "screened_out": screened_out, "top_features": dict(top)}

    def detect(self, state: AuditState) -> Finding:
        result = self.scores(state)
        flagged = result["flagged"]
        if not flagged:
            message = "No single feature predicts the target suspiciously well."
            if result["top_features"] and result["full"] is not None:
                best, score = next(iter(result["top_features"].items()))
                message += f" Best single feature: '{best}' ({score:.3f}; full model {result['full']:.3f})."
            return self._no_leak(message, **result)
        names = ", ".join(f"'{c}'" for c in flagged)
        message = f"{len(flagged)} feature(s) predict the target almost on their own: {names}. Check whether each one is available at prediction time before dropping it."
        return Finding(self.leak_type, True, len(flagged), 0.0, message, result)

    def columns_to_drop(self, state: AuditState) -> list[str]:
        if self.confirmed is not None:
            return [c for c in self.confirmed if c in state.data.columns]
        return self.scores(state)["flagged"]

    def fix(self, state: AuditState) -> AuditState:
        columns = self.columns_to_drop(state)
        return state.without_features(columns) if columns else state


class OversamplingDetector(Detector):
    """Synthetic rows from oversampling (such as SMOTE) applied before the split.

    SMOTE places each synthetic row on the straight line between two real rows of the
    same class. Real data almost never does this, so such rows can be found from the data
    alone. A synthetic training row whose parent is a test row means the model has seen
    an interpolation of that test row; a synthetic test row with training parents is
    partly a copy of training data. The fix removes both and needs a refit; without
    retraining, only the test rows can be removed.

    Only classification, with at least two numeric columns, is checked. To avoid flagging
    data that is collinear by nature, a class only counts as oversampled when its share
    of "between two others" rows is far above that of the least affected class.
    """

    leak_type = "oversampling"
    kind = "train_filter"

    def __init__(self, n_neighbors: int = 15, tolerance: float = 1e-6, min_share: float = 0.05,
                 min_ratio: float = 10.0, max_rows: int = 50000) -> None:
        self.n_neighbors = n_neighbors
        self.tolerance = tolerance
        self.min_share = min_share
        self.min_ratio = min_ratio
        self.max_rows = max_rows
        self._cache = {}

    def _numeric(self, state: AuditState) -> list[str]:
        frame = state.data[state.feature_columns].select_dtypes(include="number")
        return [c for c in frame.columns if frame[c].nunique() > 10]

    def _on_segment(self, Z: np.ndarray, members: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For each member row, whether it lies between two other members, and those two parents."""
        k = min(self.n_neighbors, len(members) - 1)
        parents = np.full((len(members), 2), -1)
        found = np.zeros(len(members), dtype=bool)
        if k < 2:
            return found, parents
        points = Z[members]
        neighbours = NearestNeighbors(n_neighbors=k + 1).fit(points).kneighbors(points)[1][:, 1:]
        first, second = np.triu_indices(k, 1)
        for start in range(0, len(members), 2000):
            block = slice(start, start + 2000)
            s = points[block][:, None, :]
            a = points[neighbours[block][:, first]]
            b = points[neighbours[block][:, second]]
            direction = b - a
            length2 = (direction ** 2).sum(axis=2)
            safe = np.where(length2 > 0, length2, 1.0)
            t = ((s - a) * direction).sum(axis=2) / safe
            residual = np.sqrt(((s - a - t[:, :, None] * direction) ** 2).sum(axis=2))
            ok = (length2 > 0) & (t > 1e-6) & (t < 1 - 1e-6) & (residual <= self.tolerance * np.sqrt(safe))
            hit = ok.any(axis=1)
            best = np.argmax(ok, axis=1)
            rows = np.arange(start, min(start + 2000, len(members)))
            found[rows] = hit
            parents[rows, 0] = neighbours[rows, first[best]]
            parents[rows, 1] = neighbours[rows, second[best]]
        return found, np.where(found[:, None], members[parents], -1)

    def scan(self, state: AuditState) -> dict | None:
        """Find synthetic rows: returns their parents and the leaking train and test rows."""
        cache_key = (id(state.data), tuple(state.train_idx[:5]), len(state.train_idx), len(state.test_idx))
        if cache_key in self._cache:
            return self._cache[cache_key]
        result = None
        numeric = self._numeric(state)
        rows = np.concatenate([state.train_idx, state.test_idx])
        y = state.data[state.target]
        task = detect_task(y.iloc[rows])
        if task != "regression" and len(numeric) >= 2 and len(rows) <= self.max_rows:
            values = state.data[numeric].to_numpy(dtype=float)
            mean = np.nanmean(values[rows], axis=0)
            std = np.nanstd(values[rows], axis=0)
            std[std == 0] = 1.0
            Z = np.nan_to_num((values - mean) / std)
            labels = y.astype(str).to_numpy()

            per_class = {}
            for label in np.unique(labels[rows]):
                members = rows[labels[rows] == label]
                found, parents = self._on_segment(Z, members)
                per_class[label] = (members, found, parents)
            cleanest = min(per_class, key=lambda c: per_class[c][1].mean())
            baseline = per_class[cleanest][1].mean()

            synthetic, parent_pairs = [], []
            shares = {}
            for label, (members, found, parents) in per_class.items():
                share = found.mean()
                shares[label] = float(share)
                if label != cleanest and share >= self.min_share and share >= self.min_ratio * max(baseline, 1e-4):
                    synthetic.append(members[found])
                    parent_pairs.append(parents[found])
            if synthetic:
                synthetic = np.concatenate(synthetic)
                parent_pairs = np.concatenate(parent_pairs)
                in_train = np.isin(synthetic, state.train_idx)
                in_test = np.isin(synthetic, state.test_idx)
                parent_in_test = np.isin(parent_pairs, state.test_idx).any(axis=1)
                parent_in_train = np.isin(parent_pairs, state.train_idx).any(axis=1)
                result = {
                    "synthetic_rows": synthetic,
                    "leaking_train_rows": synthetic[in_train & parent_in_test],
                    "leaking_test_rows": synthetic[in_test & parent_in_train],
                    "class_shares": shares,
                    "columns": numeric,
                }
        self._cache[cache_key] = result
        return result

    def detect(self, state: AuditState) -> Finding:
        result = self.scan(state)
        if result is None:
            return self._no_leak("No sign of oversampling before the split.")
        n_train = len(result["leaking_train_rows"])
        n_test = len(result["leaking_test_rows"])
        details = {k: v for k, v in result.items()}
        if n_train + n_test == 0:
            return self._no_leak(f"{len(result['synthetic_rows'])} rows look synthetic, but none cross the split.",
                                 **details)
        share = n_test / len(state.test_idx)
        message = (f"{len(result['synthetic_rows'])} rows look like SMOTE-style synthetic rows: {n_train} training "
                   f"rows were made from test rows, and {n_test} test rows ({share:.1%}) from training rows.")
        return Finding(self.leak_type, True, n_test, share, message, details)

    def fix(self, state: AuditState) -> AuditState:
        result = self.scan(state)
        if result is None:
            return state
        train = np.setdiff1d(state.train_idx, result["leaking_train_rows"])
        test = np.setdiff1d(state.test_idx, result["leaking_test_rows"])
        return state.with_split(train, test)

    def filter(self, state: AuditState) -> AuditState:
        """Without retraining, only the synthetic test rows can be removed."""
        result = self.scan(state)
        if result is None:
            return state
        return drop_test_rows(state, result["leaking_test_rows"])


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
