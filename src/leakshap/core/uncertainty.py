from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from leakshap.core.errors import AuditCancelled
from leakshap.core.evaluate import detect_task, weighted_scores
from leakshap.core.game import GameResult, run_game, shapley_matrix
from leakshap.core.state import STREAM_BASELINE, STREAM_BOOTSTRAP, STREAM_REPEAT


def percentile_interval(samples, level: float = 0.95) -> tuple[float, float]:
    samples = np.asarray(samples)
    if samples.size == 0:
        return (float("nan"), float("nan"))
    tail = (1 - level) / 2 * 100
    lo, hi = np.percentile(samples, [tail, 100 - tail])
    return (float(lo), float(hi))


@dataclass
class BootstrapResult:
    """Confidence intervals from resampling the test set (the models are not refitted).

    `unit` is "rows" or the name of the column whose groups were resampled. `scope` is
    "test sample" for one split, or "pooled" when the draws of several seed repeats
    were combined, so the interval also covers split-to-split variation.
    """

    n_boot: int
    n_used: int
    level: float
    leaky_ci: tuple[float, float]
    corrected_ci: tuple[float, float]
    inflation_ci: tuple[float, float]
    shapley_ci: dict[str, tuple[float, float]]
    inflation_samples: np.ndarray
    shapley_samples: np.ndarray
    leaky_samples: np.ndarray = None
    corrected_samples: np.ndarray = None
    unit: str = "rows"
    n_units: int = 0
    scope: str = "test sample"

    @property
    def n_skipped(self) -> int:
        return self.n_boot - self.n_used


def test_rows(game: GameResult, mask: int | None = None) -> np.ndarray:
    """The test rows that a combination of fixes scores (by default, all fixes)."""
    if mask is None:
        mask = 2 ** len(game.players) - 1
    preds, removed = game.configs[game.config_key(mask)]
    dropped = [removed[name] for name in game.filters_of(mask)]
    if not dropped:
        return preds.rows
    return preds.rows[~np.isin(preds.rows, np.concatenate(dropped))]


def draw_counts(strata, n_boot: int, rng) -> np.ndarray:
    """How often each unit is drawn in each round, drawing every stratum separately.

    `strata` gives each unit a stratum number. Each round draws as many units from a
    stratum as it holds, so every stratum keeps its size. With one stratum this is the
    ordinary bootstrap.
    """
    strata = np.asarray(strata)
    counts = np.zeros((n_boot, len(strata)), dtype=np.int32)
    for stratum in np.unique(strata):
        members = np.flatnonzero(strata == stratum)
        counts[:, members] = rng.multinomial(len(members), np.full(len(members), 1 / len(members)), size=n_boot)
    return counts


def unit_strata(codes: np.ndarray, n_units: int, y) -> np.ndarray:
    """Each unit's stratum: its class when all its rows share one class, else one mixed stratum.

    Drawing each class separately keeps both classes in every round (so the AUC can always
    be computed) and keeps their counts as observed. Units holding rows of several classes
    (a patient with positive and negative visits) are drawn together in their own stratum.
    """
    _, classes = np.unique(np.asarray(y).astype(str), return_inverse=True)
    n_classes = int(classes.max()) + 1 if len(classes) else 0
    low = np.full(n_units, n_classes)
    high = np.full(n_units, -1)
    np.minimum.at(low, codes, classes)
    np.maximum.at(high, codes, classes)
    return np.where(low == high, low, n_classes)


def unit_codes(labels, rows: np.ndarray) -> tuple[np.ndarray, int]:
    """One integer code per row for its resampling unit (its group, or the row itself)."""
    if labels is None:
        _, codes = np.unique(rows, return_inverse=True)
    else:
        _, codes = np.unique(np.asarray(labels, dtype=str)[rows], return_inverse=True)
    return codes, int(codes.max()) + 1 if len(codes) else 0


def bootstrap_game(game: GameResult, metric, state, n_boot: int = 1000, level: float = 0.95,
                   units=None, unit_name: str = "rows", progress=None, cancel=None,
                   stratify: bool | None = None) -> BootstrapResult:
    """Resample the test set and recompute every coalition score and Shapley value.

    `units` gives each data row a group label (a patient, a user). Whole groups are
    then drawn instead of single rows, because rows of the same group are not
    independent. Without it, single rows are drawn.

    For classification (`stratify`, on by default when the target is a class), each
    class is drawn separately, so every round keeps both classes and their counts.

    One draw per round is shared by every combination of fixes: each unit in any of
    their test sets gets a weight, and each combination scores its own test rows with
    those weights. So the leaky and corrected scores move together, each round is a
    complete game, and its Shapley values still add up to its inflation.
    """
    rng = state.rng(STREAM_BOOTSTRAP)
    n_players = len(game.players)
    n_masks = 2 ** n_players

    all_rows = np.unique(np.concatenate([preds.rows for preds, _ in game.configs.values()]))
    codes, n_units = unit_codes(units, all_rows)
    if stratify is None:
        stratify = detect_task(state.data[state.target]) != "regression"
    y = state.data[state.target].to_numpy()
    strata = unit_strata(codes, n_units, y[all_rows]) if stratify else np.zeros(n_units, dtype=int)
    counts = draw_counts(strata, n_boot, rng)

    scores = np.empty((n_boot, n_masks))
    for mask in range(n_masks):
        if cancel is not None and cancel.is_set():
            raise AuditCancelled("The audit was cancelled.")
        preds, removed = game.configs[game.config_key(mask)]
        dropped = [removed[name] for name in game.filters_of(mask)]
        keep = ~np.isin(preds.rows, np.concatenate(dropped)) if dropped else np.ones(len(preds), dtype=bool)
        row_codes = codes[np.searchsorted(all_rows, preds.rows)]
        weights = counts[:, row_codes] * keep
        fast = weighted_scores(metric, preds, weights)
        if fast is None:
            fast = np.array([metric(preds.subset(np.repeat(np.arange(len(preds)), row))) for row in weights])
        scores[:, mask] = fast
        if progress is not None:
            progress((mask + 1) / n_masks, f"Bootstrap: combination {mask + 1} of {n_masks}")

    scores = scores[~np.isnan(scores).any(axis=1)]
    if metric.greater_is_better:
        values = scores[:, :1] - scores
    else:
        values = scores - scores[:, :1]
    shapley = values @ shapley_matrix(n_players)
    return summarise_draws(game.players, n_boot, level, scores[:, 0], scores[:, -1], values[:, -1], shapley,
                           unit_name if units is not None else "rows", n_units)


def summarise_draws(players, n_boot, level, leaky, corrected, inflation, shapley, unit, n_units,
                    scope="test sample") -> BootstrapResult:
    """Turn bootstrap draws into percentile intervals."""
    return BootstrapResult(
        n_boot=n_boot,
        n_used=len(inflation),
        level=level,
        leaky_ci=percentile_interval(leaky, level),
        corrected_ci=percentile_interval(corrected, level),
        inflation_ci=percentile_interval(inflation, level),
        shapley_ci={name: percentile_interval(shapley[:, k], level) for k, name in enumerate(players)},
        inflation_samples=inflation,
        shapley_samples=shapley,
        leaky_samples=leaky,
        corrected_samples=corrected,
        unit=unit,
        n_units=n_units,
        scope=scope,
    )


def pool(results: list[BootstrapResult], players, level: float = 0.95) -> BootstrapResult:
    """Combine the draws of several seed repeats into one interval."""
    first = results[0]
    return summarise_draws(
        players, sum(r.n_boot for r in results), level,
        np.concatenate([r.leaky_samples for r in results]),
        np.concatenate([r.corrected_samples for r in results]),
        np.concatenate([r.inflation_samples for r in results]),
        np.vstack([r.shapley_samples for r in results]),
        first.unit, first.n_units, scope="pooled",
    )


@dataclass
class RepeatResult:
    """How much the results change when the splits and models use other seeds."""

    seeds: list[int]
    inflation: np.ndarray
    shapley: dict[str, np.ndarray]
    boots: list = field(default_factory=list)

    def summary(self) -> dict[str, tuple[float, float]]:
        """Mean and standard deviation of the inflation and each Shapley value."""
        out = {"inflation": (float(np.nanmean(self.inflation)), float(np.nanstd(self.inflation)))}
        for name, values in self.shapley.items():
            out[name] = (float(np.nanmean(values)), float(np.nanstd(values)))
        return out


def seed_repeats(state0, players, predict, metric, n_repeats: int = 5, progress=None, cancel=None,
                 bootstrap=None) -> RepeatResult:
    """Run the whole game again with `n_repeats` different seeds.

    When `bootstrap` is given (a function of a game and a state), each repeat is also
    bootstrapped, and its draws are kept in `boots` for the pooled interval.
    """
    seeds = [int(s) for s in state0.rng(STREAM_REPEAT).integers(0, 2**31 - 1, n_repeats)]
    inflation = np.empty(n_repeats)
    shapley = {p.name: np.empty(n_repeats) for p in players}
    boots = []
    for r, seed in enumerate(seeds):
        if progress is not None:
            progress(r / n_repeats, f"Seed repeat {r + 1} of {n_repeats}")
        state = replace(state0, seed=seed)
        game = run_game(state, players, predict, metric, cancel=cancel)
        inflation[r] = game.inflation
        for name in shapley:
            shapley[name][r] = game.shapley[name]
        if bootstrap is not None:
            boots.append(bootstrap(game, state))
    if progress is not None:
        progress(1.0, "Done")
    return RepeatResult(seeds, inflation, shapley, boots)


@dataclass
class BaselineResult:
    """What removing the same number of test rows at random does to the score."""

    n_removed: int
    n_draws: int
    observed: float
    baseline_interval: tuple[float, float]
    p_value: float

    @property
    def significant(self) -> bool:
        lo, hi = self.baseline_interval
        return not lo <= self.observed <= hi


def random_removal_baseline(game: GameResult, metric, state, n_draws: int = 200,
                            level: float = 0.95) -> BaselineResult | None:
    """Compare the effect of the filters with removing as many test rows at random.

    Only used when every fix is a test filter (predictions-only mode); returns None otherwise.
    """
    if not game.players or any(kind != "test_filter" for kind in game.kinds):
        return None
    preds, _ = game.configs[frozenset()]
    full = 2 ** len(game.players) - 1
    n_removed = int(game.n_test[0] - game.n_test[full])
    observed = float(game.values[full])
    if n_removed == 0:
        return BaselineResult(0, 0, observed, (0.0, 0.0), 1.0)

    rng = state.rng(STREAM_BASELINE)
    gains = []
    for _ in range(n_draws):
        keep = np.ones(len(preds), dtype=bool)
        keep[rng.choice(len(preds), size=n_removed, replace=False)] = False
        gain = metric.gain(game.scores[0], metric(preds.subset(keep)))
        if np.isfinite(gain):
            gains.append(gain)

    gains = np.array(gains)
    centre = np.median(gains)
    as_extreme = np.abs(gains - centre) >= abs(observed - centre)
    p_value = (as_extreme.sum() + 1) / (len(gains) + 1)
    return BaselineResult(n_removed, len(gains), observed, percentile_interval(gains, level), float(p_value))
