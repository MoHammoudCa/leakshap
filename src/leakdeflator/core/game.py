from __future__ import annotations

from dataclasses import dataclass, field
from math import factorial
from typing import Callable

import numpy as np

from leakdeflator.core.errors import AuditCancelled
from leakdeflator.core.evaluate import Metric, PredictionSet
from leakdeflator.core.state import AuditState

ProgressFn = Callable[[float, str], None]

ORDER = ["group_leakage", "hidden_groups", "temporal_leakage", "target_proxy", "id_leakage",
         "missingness_proxy", "target_encoding", "oversampling", "exact_duplicates", "near_duplicates"]


@dataclass(frozen=True)
class Player:
    """One fix in the Shapley game.

    `apply` applies the fix. `as_filter` is the test-rows-only version, used when the
    group and temporal re-splits are combined.
    """

    name: str
    kind: str
    apply: Callable[[AuditState], AuditState] = field(compare=False)
    as_filter: Callable[[AuditState], AuditState] | None = field(default=None, compare=False)


def make_players(detectors, mode: str = "retrain") -> list[Player]:
    """Turn detectors into players, sorted in the order the fixes are applied.

    In predictions-only mode every player only removes test rows, and the
    target-proxy detector is left out because it needs retraining.
    """
    players = []
    for det in sorted(detectors, key=lambda d: ORDER.index(d.leak_type)):
        if mode == "predictions":
            if det.supports_filter:
                players.append(Player(det.leak_type, "test_filter", det.filter))
        else:
            as_filter = det.filter if det.supports_filter else None
            players.append(Player(det.leak_type, det.kind, det.fix, as_filter))
    return players


TraceFn = Callable[[Player, str, AuditState, AuditState], None]


def step(player: Player, how: str, state: AuditState, trace: TraceFn | None = None) -> AuditState:
    """Apply one fix ("apply" or "filter"); `trace(player, how, before, after)` sees every step."""
    after = player.as_filter(state) if how == "filter" else player.apply(state)
    if trace is not None:
        trace(player, how, state, after)
    return after


def base_state(state0: AuditState, players, trace: TraceFn | None = None) -> AuditState:
    """Apply the re-splits, feature drops, train filters and feature fixes of a coalition (not its test filters).

    With both group and temporal leakage, the data is split by time and then test rows
    whose group is still in train are dropped. Feature fixes (a rebuilt target encoding)
    come last, so they are learned from the training rows the other fixes leave: after
    the oversampling fix has removed the synthetic training rows, not before.
    """
    resplits = {p.name: p for p in players if p.kind == "resplit"}
    group = resplits.get("group_leakage") or resplits.get("hidden_groups")
    temporal = resplits.get("temporal_leakage")

    state = state0
    if group and temporal:
        state = step(group, "filter", step(temporal, "apply", state, trace), trace)
    elif group:
        state = step(group, "apply", state, trace)
    elif temporal:
        state = step(temporal, "apply", state, trace)

    for p in players:
        if p.kind in ("feature_drop", "train_filter"):
            state = step(p, "apply", state, trace)
    for p in players:
        if p.kind == "feature_fix":
            state = step(p, "apply", state, trace)
    return state


def members(mask: int, n: int) -> list[int]:
    """The player positions in a coalition bitmask (bit k set = player k is in)."""
    return [k for k in range(n) if mask >> k & 1]


def shapley_values(values: np.ndarray, n: int) -> np.ndarray:
    """Exact Shapley values. `values[mask]` is the payout of coalition `mask`."""
    phi = np.zeros(n)
    for i in range(n):
        for mask in range(2 ** n):
            if mask >> i & 1:
                continue
            s = len(members(mask, n))
            weight = factorial(s) * factorial(n - s - 1) / factorial(n)
            phi[i] += weight * (values[mask | 1 << i] - values[mask])
    return phi


def shapley_matrix(n: int) -> np.ndarray:
    """A matrix M with `shapley_values(v, n) == v @ M`, to compute many games at once."""
    identity = np.eye(2 ** n)
    return np.array([shapley_values(identity[mask], n) for mask in range(2 ** n)]).reshape(2 ** n, n)


def interaction_values(values: np.ndarray, n: int) -> np.ndarray:
    """Pairwise Shapley interaction index.

    Negative: the two fixes overlap (each removes some of the same inflation).
    Positive: the two leaks mask each other (fixing one alone changes little).
    """
    result = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            total = 0.0
            for mask in range(2 ** n):
                if mask >> i & 1 or mask >> j & 1:
                    continue
                s = len(members(mask, n))
                weight = factorial(s) * factorial(n - s - 2) / factorial(n - 1)
                both = values[mask | 1 << i | 1 << j]
                total += weight * (both - values[mask | 1 << i] - values[mask | 1 << j] + values[mask])
            result[i, j] = result[j, i] = total
    return result


@dataclass
class GameResult:
    """Scores and attributions for every coalition of fixes.

    `scores[mask]` and `values[mask]` are indexed by coalition bitmask.
    `values[mask]` is the inflation that coalition removes (positive = the leaks helped).
    """

    players: list[str]
    kinds: list[str]
    metric: str
    scores: np.ndarray
    values: np.ndarray
    n_train: np.ndarray
    n_test: np.ndarray
    n_model_calls: int
    shapley: dict[str, float]
    interactions: dict[tuple[str, str], float]
    alone: dict[str, float]
    leave_one_out: dict[str, float]
    configs: dict = field(repr=False, default_factory=dict)

    @property
    def leaky(self) -> float:
        return float(self.scores[0])

    @property
    def corrected(self) -> float:
        return float(self.scores[-1])

    @property
    def inflation(self) -> float:
        return float(self.values[-1])

    def config_key(self, mask: int) -> frozenset:
        """The re-splits and feature drops in a coalition; these decide the model."""
        n = len(self.players)
        return frozenset(self.players[k] for k in members(mask, n) if self.kinds[k] != "test_filter")

    def filters_of(self, mask: int) -> list[str]:
        """The test filters in a coalition."""
        n = len(self.players)
        return [self.players[k] for k in members(mask, n) if self.kinds[k] == "test_filter"]

    def smallest_fix_set(self, share: float = 0.9) -> dict | None:
        """The fewest fixes that together remove at least `share` of the inflation.

        Ties go to the set that removes more. Returns None when there is no inflation.
        """
        n = len(self.players)
        total = self.inflation
        if n == 0 or not total > 0:
            return None
        best = None
        for mask in range(1, 2 ** n):
            removed = self.values[mask]
            if np.isnan(removed) or removed < share * total:
                continue
            candidate = (len(members(mask, n)), -removed, mask)
            if best is None or candidate < best:
                best = candidate
        _, minus_removed, mask = best
        return {"fixes": [self.players[k] for k in members(mask, n)], "share_removed": -minus_removed / total}

    def coalition_table(self) -> list[dict]:
        rows = []
        for mask in range(len(self.scores)):
            rows.append({
                "fixes": [self.players[k] for k in members(mask, len(self.players))],
                "score": float(self.scores[mask]),
                "inflation_removed": float(self.values[mask]),
                "n_train": int(self.n_train[mask]),
                "n_test": int(self.n_test[mask]),
            })
        return rows


def run_game(
    state0: AuditState,
    players,
    predict: Callable[[AuditState], PredictionSet],
    metric: Metric,
    progress: ProgressFn | None = None,
    cancel=None,
) -> GameResult:
    """Score every combination of fixes and split the inflation with Shapley values.

    `predict` turns a state into predictions for its test rows (training the reference
    model, or looking up a predictions file). The model only depends on the re-splits and
    feature drops, so it is called once per such combination and the results are reused.
    """
    players = list(players)
    n = len(players)
    n_masks = 2 ** n
    scores = np.full(n_masks, np.nan)
    n_train = np.zeros(n_masks, dtype=int)
    n_test = np.zeros(n_masks, dtype=int)
    cache = {}

    for mask in range(n_masks):
        if cancel is not None and cancel.is_set():
            raise AuditCancelled("The audit was cancelled.")
        in_coalition = [players[k] for k in members(mask, n)]
        model_players = [p for p in in_coalition if p.kind != "test_filter"]
        filter_players = [p for p in in_coalition if p.kind == "test_filter"]
        key = frozenset(p.name for p in model_players)

        if key not in cache:
            if progress is not None:
                progress(mask / n_masks, f"Scoring with fixes: {', '.join(sorted(key)) or 'none'}")
            state = base_state(state0, model_players)
            cache[key] = (state, predict(state), {})
        state, preds, removed = cache[key]

        for p in filter_players:
            if p.name not in removed:
                removed[p.name] = np.setdiff1d(state.test_idx, p.apply(state).test_idx)
        dropped = [removed[p.name] for p in filter_players]
        keep = ~np.isin(preds.rows, np.concatenate(dropped)) if dropped else np.ones(len(preds), dtype=bool)

        scores[mask] = metric(preds.subset(keep))
        n_train[mask] = len(state.train_idx)
        n_test[mask] = keep.sum()

    values = np.array([metric.gain(scores[0], s) for s in scores])
    names = [p.name for p in players]
    phi = shapley_values(values, n)
    pairs = interaction_values(values, n)
    full = n_masks - 1
    if progress is not None:
        progress(1.0, "Done")

    return GameResult(
        players=names,
        kinds=[p.kind for p in players],
        metric=metric.name,
        scores=scores,
        values=values,
        n_train=n_train,
        n_test=n_test,
        n_model_calls=len(cache),
        shapley={name: float(phi[k]) for k, name in enumerate(names)},
        interactions={(names[i], names[j]): float(pairs[i, j]) for i in range(n) for j in range(i + 1, n)},
        alone={name: float(values[1 << k]) for k, name in enumerate(names)},
        leave_one_out={name: float(values[full] - values[full ^ 1 << k]) for k, name in enumerate(names)},
        configs={key: (preds, removed) for key, (_, preds, removed) in cache.items()},
    )
