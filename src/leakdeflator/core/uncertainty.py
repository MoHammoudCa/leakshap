from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from scipy.special import ndtr, ndtri

from leakdeflator.core.errors import AuditCancelled
from leakdeflator.core.evaluate import detect_task, weighted_scores
from leakdeflator.core.game import GameResult, run_game, shapley_matrix
from leakdeflator.core.state import STREAM_BASELINE, STREAM_BOOTSTRAP, STREAM_REPEAT

MIN_BCA_UNITS = 10            # fewer resampling units than this: percentile intervals
MAX_JACKKNIFE_BLOCKS = 1000   # above this many units, the jackknife leaves out blocks of units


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
    were combined, so the interval also covers split-to-split variation. `method` is
    "bca" when at least one interval is BCa, else "percentile"; `methods` gives the
    method of each interval ("leaky score", "corrected score", "inflation", and
    "Shapley value of <player>"); `notes` say where BCa fell back to percentile.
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
    method: str = "percentile"
    notes: list = field(default_factory=list)
    methods: dict = field(default_factory=dict)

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


def score_weights(metric, preds, weights: np.ndarray) -> np.ndarray:
    """One score per row of `weights` (how often each prediction counts)."""
    fast = weighted_scores(metric, preds, weights)
    if fast is None:
        fast = np.array([metric(preds.subset(np.repeat(np.arange(len(preds)), row))) for row in weights])
    return fast


def game_values(metric, scores: np.ndarray, n_players: int) -> tuple[np.ndarray, np.ndarray]:
    """Gains over the leaky score and Shapley values for each row of coalition scores."""
    values = scores[:, :1] - scores if metric.greater_is_better else scores - scores[:, :1]
    return values, values @ shapley_matrix(n_players)


def bootstrap_game(game: GameResult, metric, state, n_boot: int = 2000, level: float = 0.95,
                   units=None, unit_name: str = "rows", progress=None, cancel=None, method: str = "bca",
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

    `method` is "bca" (bias-corrected and accelerated, the default) or "percentile".
    BCa needs a jackknife: each unit is left out in turn (its weight set to 0, no
    retraining); above `MAX_JACKKNIFE_BLOCKS` units, blocks of units are left out instead.
    """
    rng = state.rng(STREAM_BOOTSTRAP)
    n_players = len(game.players)
    n_masks = 2 ** n_players

    all_rows = np.unique(np.concatenate([preds.rows for preds, _ in game.configs.values()]))
    codes, n_units = unit_codes(units, all_rows)
    y = state.data[state.target].to_numpy()
    if stratify is None:
        stratify = detect_task(state.data[state.target]) != "regression"
    strata = unit_strata(codes, n_units, y[all_rows]) if stratify else np.zeros(n_units, dtype=int)
    counts = draw_counts(strata, n_boot, rng)

    jackknife = method == "bca" and n_units >= MIN_BCA_UNITS
    n_blocks = min(n_units, MAX_JACKKNIFE_BLOCKS)
    block_of_unit = np.arange(n_units) % max(n_blocks, 1)

    scores = np.empty((n_boot, n_masks))
    mask_units = np.empty(n_masks, dtype=int)          # distinct units in each combination's test set
    jack_scores = np.empty((n_blocks + 1, n_masks)) if jackknife else None   # row 0: the observed scores
    for mask in range(n_masks):
        if cancel is not None and cancel.is_set():
            raise AuditCancelled("The audit was cancelled.")
        preds, removed = game.configs[game.config_key(mask)]
        dropped = [removed[name] for name in game.filters_of(mask)]
        keep = ~np.isin(preds.rows, np.concatenate(dropped)) if dropped else np.ones(len(preds), dtype=bool)
        row_codes = codes[np.searchsorted(all_rows, preds.rows)]
        mask_units[mask] = len(np.unique(row_codes[keep]))
        scores[:, mask] = score_weights(metric, preds, counts[:, row_codes] * keep)
        if jackknife:
            left_out = block_of_unit[row_codes] + 1      # jackknife row j + 1 leaves out block j
            step = max(1, int(4e6 // max(len(preds), 1)))
            for start in range(0, n_blocks + 1, step):
                stop = min(start + step, n_blocks + 1)
                weights = np.ones((stop - start, len(preds)), dtype=np.int32)
                inside = (left_out >= start) & (left_out < stop)
                weights[left_out[inside] - start, np.flatnonzero(inside)] = 0
                jack_scores[start:stop, mask] = score_weights(metric, preds, weights * keep)
        if progress is not None:
            progress((mask + 1) / n_masks, f"Bootstrap: combination {mask + 1} of {n_masks}")

    scores = scores[~np.isnan(scores).any(axis=1)]
    values, shapley = game_values(metric, scores, n_players)
    observed = jack = None
    if jackknife:
        jack_values, jack_shapley = game_values(metric, jack_scores, n_players)
        table = np.column_stack([jack_scores[:, 0], jack_scores[:, -1], jack_values[:, -1], jack_shapley])
        observed, jack = table[0], table[1:]
    # the units behind each number: the leaky score its own test set, the corrected score its
    # own, the inflation both, and each Shapley value every combination of fixes
    column_units = [mask_units[0], mask_units[-1], min(mask_units[0], mask_units[-1])]
    column_units += [int(mask_units.min())] * n_players
    return summarise_draws(game.players, n_boot, level, scores[:, 0], scores[:, -1], values[:, -1], shapley,
                           unit_name if units is not None else "rows", n_units, method=method,
                           observed=observed, jackknife=jack, column_units=column_units)


def bca_interval(samples, observed: float, jackknife, level: float = 0.95) -> tuple[tuple[float, float], str | None]:
    """Bias-corrected and accelerated (BCa) bootstrap interval (Efron 1987), computed as SciPy does.

    The bias correction comes from the share of rounds below the observed value (ties
    count half); the acceleration from the skewness of the jackknife values. Returns the
    interval and None, or the percentile interval and a note saying why BCa was not used.
    """
    samples = np.asarray(samples, dtype=float)
    jackknife = np.asarray(jackknife, dtype=float)
    if samples.size == 0:
        return (float("nan"), float("nan")), None
    share = ((samples < observed).sum() + (samples <= observed).sum()) / (2 * samples.size)
    if not 0 < share < 1:
        return percentile_interval(samples, level), ("every round fell on one side of the observed value, "
                                                     "so the percentile interval is used")
    if jackknife.size < 2 or not np.isfinite(jackknife).all():
        return percentile_interval(samples, level), ("the jackknife could not be computed, "
                                                     "so the percentile interval is used")
    z0 = ndtri(share)
    spread = jackknife.mean() - jackknife
    denominator = 6.0 * (spread ** 2).sum() ** 1.5
    acceleration = (spread ** 3).sum() / denominator if denominator > 0 else 0.0
    z = ndtri(np.array([(1 - level) / 2, (1 + level) / 2]))
    adjusted = ndtr(z0 + (z0 + z) / (1 - acceleration * (z0 + z)))
    if not np.isfinite(adjusted).all():
        return percentile_interval(samples, level), ("the BCa correction was not finite, "
                                                     "so the percentile interval is used")
    low, high = np.percentile(samples, adjusted * 100)
    return (float(low), float(high)), None


def summarise_draws(players, n_boot, level, leaky, corrected, inflation, shapley, unit, n_units,
                    scope="test sample", method="percentile", observed=None, jackknife=None,
                    column_units=None) -> BootstrapResult:
    """Turn bootstrap draws into intervals: percentile, or BCa when asked and possible.

    BCa needs the observed values and the jackknife values, in the order leaky,
    corrected, inflation, then one column per player. `column_units` gives, in the
    same order, how many units are behind each number (the test sets it is computed
    on). A number with fewer than `MIN_BCA_UNITS` units, or where BCa cannot be
    computed, gets a percentile interval and a note.
    """
    columns = [("leaky score", leaky), ("corrected score", corrected), ("inflation", inflation)]
    columns += [(f"Shapley value of {name}", shapley[:, k]) for k, name in enumerate(players)]
    notes = []
    use_bca = method == "bca"
    if use_bca and n_units < MIN_BCA_UNITS:
        notes.append(f"Only {n_units} resampling units (fewer than {MIN_BCA_UNITS}), so percentile intervals "
                     "are used instead of BCa.")
        use_bca = False
    elif use_bca and (jackknife is None or not np.isfinite(jackknife).all()):
        notes.append("Leaving one unit out made some scores impossible to compute, so percentile intervals "
                     "are used instead of BCa.")
        use_bca = False
    intervals = []
    methods = {}
    few_units = []
    for k, (name, samples) in enumerate(columns):
        behind = n_units if column_units is None else int(column_units[k])
        if use_bca and behind < MIN_BCA_UNITS:
            interval = percentile_interval(samples, level)
            few_units.append(f"{name} ({behind} units)")
        elif use_bca:
            interval, note = bca_interval(samples, observed[k], jackknife[:, k], level)
            if note:
                notes.append(f"{name}: {note}.")
            else:
                methods[name] = "bca"
        else:
            interval = percentile_interval(samples, level)
        methods.setdefault(name, "percentile")
        intervals.append(interval)
    if few_units:
        notes.append(f"Percentile intervals for numbers based on fewer than {MIN_BCA_UNITS} units: "
                     + ", ".join(few_units) + ".")
    return BootstrapResult(
        n_boot=n_boot,
        n_used=len(inflation),
        level=level,
        leaky_ci=intervals[0],
        corrected_ci=intervals[1],
        inflation_ci=intervals[2],
        shapley_ci={name: intervals[3 + k] for k, name in enumerate(players)},
        inflation_samples=inflation,
        shapley_samples=shapley,
        leaky_samples=leaky,
        corrected_samples=corrected,
        unit=unit,
        n_units=n_units,
        scope=scope,
        method="bca" if "bca" in methods.values() else "percentile",
        notes=notes,
        methods=methods,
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
        return bool(np.isfinite(self.observed)) and not lo <= self.observed <= hi


def score_interval(metric, preds, state, units=None, n_boot: int = 2000, level: float = 0.95,
                   stratify: bool | None = None) -> tuple[float, float]:
    """Percentile interval of one prediction set's score, resampling its test rows (or groups)."""
    if not n_boot:
        return (float("nan"), float("nan"))
    codes, n_units = unit_codes(units, preds.rows)
    if stratify is None:
        stratify = detect_task(state.data[state.target]) != "regression"
    y = state.data[state.target].to_numpy()[preds.rows]
    strata = unit_strata(codes, n_units, y) if stratify else np.zeros(n_units, dtype=int)
    counts = draw_counts(strata, n_boot, state.rng(STREAM_BOOTSTRAP))
    scores = score_weights(metric, preds, counts[:, codes])
    return percentile_interval(scores[~np.isnan(scores)], level)


def paired_difference(metric, first, second, state, units=None, n_boot: int = 2000, level: float = 0.95,
                      stratify: bool | None = None) -> tuple[float, tuple[float, float]]:
    """`first` minus `second` as a gain (as for the inflation), with a percentile interval.

    Both prediction sets must cover the same test rows (for example one model trained
    with and without some columns). Each round draws the rows (or whole groups, with
    `units`) once and scores both sets on that draw, so the interval is paired.
    """
    sign = 1.0 if metric.greater_is_better else -1.0
    observed = sign * (metric(first) - metric(second))
    if not n_boot:
        return float(observed), (float("nan"), float("nan"))
    if not np.array_equal(first.rows, second.rows):
        raise ValueError("Both prediction sets must cover the same test rows.")
    codes, n_units = unit_codes(units, first.rows)
    if stratify is None:
        stratify = detect_task(state.data[state.target]) != "regression"
    y = state.data[state.target].to_numpy()[first.rows]
    strata = unit_strata(codes, n_units, y) if stratify else np.zeros(n_units, dtype=int)
    counts = draw_counts(strata, n_boot, state.rng(STREAM_BOOTSTRAP))
    weights = counts[:, codes]
    differences = sign * (score_weights(metric, first, weights) - score_weights(metric, second, weights))
    differences = differences[~np.isnan(differences)]
    return float(observed), percentile_interval(differences, level)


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
    if not np.isfinite(observed):
        return None  # the fixes leave nothing to score, so there is no change to compare

    rng = state.rng(STREAM_BASELINE)
    gains = []
    for _ in range(n_draws):
        keep = np.ones(len(preds), dtype=bool)
        keep[rng.choice(len(preds), size=n_removed, replace=False)] = False
        gain = metric.gain(game.scores[0], metric(preds.subset(keep)))
        if np.isfinite(gain):
            gains.append(gain)

    gains = np.array(gains)
    if len(gains) == 0:
        return None
    centre = np.median(gains)
    as_extreme = np.abs(gains - centre) >= abs(observed - centre)
    p_value = (as_extreme.sum() + 1) / (len(gains) + 1)
    return BaselineResult(n_removed, len(gains), observed, percentile_interval(gains, level), float(p_value))
