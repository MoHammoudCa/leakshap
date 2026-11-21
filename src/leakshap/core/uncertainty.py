from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from leakshap.core.errors import AuditCancelled
from leakshap.core.evaluate import weighted_scores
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
    """Confidence intervals from resampling the test rows (the models are not refitted)."""

    n_boot: int
    n_used: int
    level: float
    leaky_ci: tuple[float, float]
    corrected_ci: tuple[float, float]
    inflation_ci: tuple[float, float]
    shapley_ci: dict[str, tuple[float, float]]
    inflation_samples: np.ndarray
    shapley_samples: np.ndarray

    @property
    def n_skipped(self) -> int:
        return self.n_boot - self.n_used


def bootstrap_game(game: GameResult, metric, state, n_boot: int = 1000, level: float = 0.95,
                   progress=None, cancel=None) -> BootstrapResult:
    """Resample the test rows and recompute every coalition score and Shapley value.

    In each round, the test rows of each model are resampled once with replacement, and
    every coalition keeps the resampled rows that survive its filters. So each round is a
    complete game, and its Shapley values still add up to its inflation. All rounds are
    scored together, as weights on the predictions.
    """
    rng = state.rng(STREAM_BOOTSTRAP)
    n_players = len(game.players)
    n_masks = 2 ** n_players

    counts = {}
    for key, (preds, _) in game.configs.items():
        n = len(preds)
        draws = rng.integers(0, n, size=(n_boot, n))
        offsets = np.arange(n_boot)[:, None] * n
        counts[key] = np.bincount((draws + offsets).ravel(), minlength=n_boot * n).reshape(n_boot, n)

    scores = np.empty((n_boot, n_masks))
    for mask in range(n_masks):
        if cancel is not None and cancel.is_set():
            raise AuditCancelled("The audit was cancelled.")
        key = game.config_key(mask)
        preds, removed = game.configs[key]
        dropped = [removed[name] for name in game.filters_of(mask)]
        keep = ~np.isin(preds.rows, np.concatenate(dropped)) if dropped else np.ones(len(preds), dtype=bool)
        weights = counts[key] * keep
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

    return BootstrapResult(
        n_boot=n_boot,
        n_used=len(scores),
        level=level,
        leaky_ci=percentile_interval(scores[:, 0], level),
        corrected_ci=percentile_interval(scores[:, -1], level),
        inflation_ci=percentile_interval(values[:, -1], level),
        shapley_ci={name: percentile_interval(shapley[:, k], level) for k, name in enumerate(game.players)},
        inflation_samples=values[:, -1],
        shapley_samples=shapley,
    )


@dataclass
class RepeatResult:
    """How much the results change when the splits and models use other seeds."""

    seeds: list[int]
    inflation: np.ndarray
    shapley: dict[str, np.ndarray]

    def summary(self) -> dict[str, tuple[float, float]]:
        """Mean and standard deviation of the inflation and each Shapley value."""
        out = {"inflation": (float(np.nanmean(self.inflation)), float(np.nanstd(self.inflation)))}
        for name, values in self.shapley.items():
            out[name] = (float(np.nanmean(values)), float(np.nanstd(values)))
        return out


def seed_repeats(state0, players, predict, metric, n_repeats: int = 5, progress=None, cancel=None) -> RepeatResult:
    """Run the whole game again with `n_repeats` different seeds."""
    seeds = [int(s) for s in state0.rng(STREAM_REPEAT).integers(0, 2**31 - 1, n_repeats)]
    inflation = np.empty(n_repeats)
    shapley = {p.name: np.empty(n_repeats) for p in players}
    for r, seed in enumerate(seeds):
        if progress is not None:
            progress(r / n_repeats, f"Seed repeat {r + 1} of {n_repeats}")
        game = run_game(replace(state0, seed=seed), players, predict, metric, cancel=cancel)
        inflation[r] = game.inflation
        for name in shapley:
            shapley[name][r] = game.shapley[name]
    if progress is not None:
        progress(1.0, "Done")
    return RepeatResult(seeds, inflation, shapley)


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
