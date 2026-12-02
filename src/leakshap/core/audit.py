from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from leakshap.core.detectors import (
    ExactDuplicateDetector,
    batch_confounding,
    GroupLeakageDetector,
    HiddenGroupDetector,
    NearDuplicateDetector,
    OversamplingDetector,
    TargetProxyDetector,
    TemporalLeakageDetector,
)
from leakshap.core.errors import InputError
from leakshap.core.evaluate import chance_score, detect_task, fit_predict, get_metric
from leakshap.core.game import GameResult, base_state, make_players, run_game
from leakshap.core.sensitivity import preprocessing_sensitivity
from leakshap.core.uncertainty import bootstrap_game, pool, random_removal_baseline, seed_repeats, test_rows


def json_safe(value):
    """Convert numpy numbers, arrays and NaN so the value can be saved as JSON."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_safe(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return None if math.isnan(value) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def scaled_progress(progress, start: float, end: float):
    """Map a step's progress (0 to 1) onto part of the overall progress bar."""
    if progress is None:
        return None
    return lambda fraction, message: progress(start + (end - start) * fraction, message)


MIN_TEST_GROUPS = 10
MIN_TEST_CLASS = 10      # test rows of the smaller class below this: the score is unreliable
MIN_TEST_ROWS = 30       # test rows below this (no groups): the interval is unreliable


def method_name(boot, number: str = "inflation") -> str:
    """The method of one interval (by default the inflation's, the headline) in a word."""
    return "BCa" if boot.methods.get(number, boot.method) == "bca" else "percentile"


def interval_basis(boot, repeats=None) -> str:
    """Plain words for what an interval resamples and how it is read off."""
    what = "test rows" if boot.unit == "rows" else f"groups of '{boot.unit}'"
    text = f"{method_name(boot)} bootstrap of {what}"
    if boot.scope == "pooled" and repeats is not None:
        text += f", pooled over {len(repeats.seeds) + 1} splits"
    return text


def small_test_warnings(state, task: str, rows: np.ndarray, grouped: bool) -> list[str]:
    """Warnings when the corrected test set is too small for a reliable score or interval."""
    warnings = []
    target = state.data[state.target]
    if task != "regression":
        classes = np.unique(target.astype(str))
        counts = pd.Series(target.to_numpy()[rows].astype(str)).value_counts().reindex(classes, fill_value=0)
        if counts.min() < MIN_TEST_CLASS:
            warnings.append(f"Only {counts.min()} test rows are in the smaller class ('{counts.idxmin()}') after "
                            f"the fixes; with fewer than {MIN_TEST_CLASS}, the score and its interval are unreliable.")
    if not grouped and state.group_col is None and len(rows) < MIN_TEST_ROWS:
        warnings.append(f"Only {len(rows)} test rows are left after the fixes and there is no group column; "
                        f"with fewer than {MIN_TEST_ROWS}, the interval is unreliable.")
    return warnings


@dataclass
class AuditResult:
    """Everything the report shows."""

    mode: str
    task: str
    metric: str
    reported: float | None
    game: GameResult
    bootstrap: object = None
    baseline: object = None
    repeats: object = None
    findings: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    chance: float | None = None
    pooled: object = None
    extra_scores: dict = field(default_factory=dict)

    @property
    def interval(self):
        """The main intervals: pooled over seed repeats when there are any, else this split's."""
        return self.pooled if self.pooled is not None else self.bootstrap

    @property
    def leaky(self) -> float:
        return self.game.leaky

    @property
    def corrected(self) -> float:
        return self.game.corrected

    @property
    def inflation(self) -> float:
        return self.game.inflation

    @property
    def inflation_ci(self):
        return self.interval.inflation_ci if self.interval else None

    @property
    def shapley(self) -> dict:
        return self.game.shapley

    @property
    def interactions(self) -> dict:
        return self.game.interactions

    def summary(self) -> str:
        """A few lines in plain language."""
        line = (f"{self.metric}: leaky {self.leaky:.3f} -> corrected {self.corrected:.3f}; "
                f"inflation {self.inflation:+.3f}")
        main = self.interval
        if main and not math.isnan(main.inflation_ci[0]):
            lo, hi = main.inflation_ci
            line += f" [95% CI {lo:+.3f} to {hi:+.3f}]"
        lines = [line]
        if main:
            lines.append(f"Interval: {interval_basis(main, self.repeats)}.")
        if self.pooled is not None and not math.isnan(self.bootstrap.inflation_ci[0]):
            lo, hi = self.bootstrap.inflation_ci
            lines.append(f"This split only (test sample, {method_name(self.bootstrap)}): {lo:+.3f} to {hi:+.3f}.")
        if self.bootstrap is not None:
            lines += [f"Interval note: {note}" for note in self.bootstrap.notes]
        if self.chance is not None:
            lines.append(f"A model with no skill would score {self.chance:.3f}.")
        without = self.extra_scores.get("corrected_without_oversampling")
        if without is not None:
            lines.append(f"Corrected score without oversampling (for comparison): {without:.3f}. "
                         "The main corrected score re-applies oversampling to the training rows only.")
        if self.repeats is not None:
            mean, sd = self.repeats.summary()["inflation"]
            lines.append(f"Across {len(self.repeats.seeds)} seeds: inflation {mean:+.3f} (sd {sd:.3f}).")
        if self.reported is not None:
            lines.append(f"Reported score from the predictions file: {self.reported:.3f}")
        for name, value in sorted(self.shapley.items(), key=lambda item: -abs(item[1])):
            lines.append(f"  {name:<18} {value:+.3f}")
        best = self.game.smallest_fix_set()
        if best is not None and len(best["fixes"]) < len(self.shapley):
            lines.append(f"Fixing only {' and '.join(best['fixes'])} removes {best['share_removed']:.0%} of the inflation.")
        if self.baseline is not None:
            where = "beyond" if self.baseline.significant else "within"
            lines.append(f"Change is {where} what random removal of {self.baseline.n_removed} rows gives "
                         f"(p = {self.baseline.p_value:.3f}).")
        for warning in self.warnings:
            lines.append(f"Warning: {warning}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """Everything as a JSON-friendly dictionary."""
        boot = self.interval
        result = {
            "mode": self.mode,
            "task": self.task,
            "metric": self.metric,
            "scores": {"reported": self.reported, "leaky": self.leaky, "corrected": self.corrected,
                       "chance": self.chance, **self.extra_scores},
            "inflation": {"value": self.inflation, "ci95": boot.inflation_ci if boot else None},
            "shapley": {
                name: {"value": value, "ci95": boot.shapley_ci[name] if boot else None}
                for name, value in self.shapley.items()
            },
            "interactions": {f"{a}|{b}": value for (a, b), value in self.interactions.items()},
            "alone": self.game.alone,
            "leave_one_out": self.game.leave_one_out,
            "smallest_fix_set_90": self.game.smallest_fix_set(),
            "coalitions": self.game.coalition_table(),
            "n_model_calls": self.game.n_model_calls,
            "bootstrap": None,
            "random_removal_baseline": None,
            "seed_repeats": None,
            "findings": [finding.to_dict() for finding in self.findings.values()],
            "warnings": self.warnings,
        }
        if boot:
            result["bootstrap"] = {"n_boot": boot.n_boot, "n_used": boot.n_used,
                                   "leaky_ci95": boot.leaky_ci, "corrected_ci95": boot.corrected_ci,
                                   "ci_unit": boot.unit, "ci_scope": boot.scope, "n_units": boot.n_units,
                                   "ci_method": boot.method, "ci_methods": boot.methods, "ci_notes": boot.notes}
            if self.pooled is not None:
                single = self.bootstrap
                result["bootstrap"]["test_sample"] = {
                    "n_boot": single.n_boot, "n_used": single.n_used, "inflation_ci95": single.inflation_ci,
                    "leaky_ci95": single.leaky_ci, "corrected_ci95": single.corrected_ci,
                    "shapley_ci95": single.shapley_ci, "ci_method": single.method, "ci_methods": single.methods,
                    "ci_notes": single.notes}
        if self.baseline:
            b = self.baseline
            result["random_removal_baseline"] = {"n_removed": b.n_removed, "n_draws": b.n_draws,
                                                 "interval95": b.baseline_interval, "p_value": b.p_value,
                                                 "significant": b.significant}
        if self.repeats:
            summary = self.repeats.summary()
            result["seed_repeats"] = {"seeds": self.repeats.seeds,
                                      "summary": {k: {"mean": m, "sd": s} for k, (m, s) in summary.items()}}
        return json_safe(result)


class Audit:
    """One audit of one dataset and split: load, detect, confirm, quantify, export."""

    def __init__(self, state, predictions=None, task=None, warnings=(), sources=None) -> None:
        self.state = state
        self.predictions = predictions
        audited = np.concatenate([state.train_idx, state.test_idx])
        self.task = task or detect_task(state.data[state.target].iloc[audited])
        self.warnings = list(warnings)
        self.sources = dict(sources or {})
        self.detectors = {}
        self.findings = {}
        self.settings = {}
        self.result = None
        self.sensitivity = None

    @classmethod
    def from_files(cls, data, split, target, predictions=None, group_col=None, time_col=None,
                   id_col=None, seed: int = 42, task=None, positive_label=None) -> Audit:
        """Load the data, the split and (optionally) a predictions file."""
        from leakshap.io.loaders import load_data, load_predictions

        loaded = load_data(data, split, target, group_col, time_col, id_col, seed)
        state = loaded.state
        if task is None:
            audited = np.concatenate([state.train_idx, state.test_idx])
            task = detect_task(state.data[target].iloc[audited])
        preds = None
        if predictions is not None:
            preds = load_predictions(predictions, state, task, positive_label)

        sources = {
            "data": as_path(data),
            "split": as_path(split) if isinstance(split, (str, Path)) else None,
            "predictions": as_path(predictions) if isinstance(predictions, (str, Path)) else None,
            "target": target,
            "group_col": group_col,
            "time_col": time_col,
            "id_col": id_col,
            "seed": seed,
            "task": task,
            "positive_label": positive_label,
        }
        return cls(state, preds, task, loaded.warnings, sources)

    @property
    def mode(self) -> str:
        """"predictions" when a predictions file was given (no retraining), else "retrain"."""
        return "predictions" if self.predictions is not None else "retrain"

    def detect(self, near_ratio: float = 0.05, temporal_gap: float = 0.0, batch_col=None,
               date_format: str | None = None) -> list:
        """Run every detector that applies. No model is trained here.

        `batch_col` (a site, plate or study column) adds a confounding check that is
        reported but not fixed. `date_format` (such as "%d/%m/%Y") says how the time
        column's text dates are written; without it, ISO dates are read first and
        day/month or month/day is decided from the data.
        """
        if batch_col is not None and batch_col not in self.state.data.columns:
            raise InputError(f"The batch column '{batch_col}' is not in the data.")
        detectors = [ExactDuplicateDetector(), NearDuplicateDetector(ratio=near_ratio)]
        if self.state.group_col:
            detectors.append(GroupLeakageDetector())
        else:
            detectors.append(HiddenGroupDetector())
        if self.state.time_col:
            detectors.append(TemporalLeakageDetector(gap=temporal_gap, date_format=date_format))
        if self.task != "regression":
            detectors.append(OversamplingDetector())
        if self.mode == "retrain":
            detectors.append(TargetProxyDetector(confirmed=[]))

        self.detectors = {d.leak_type: d for d in detectors}
        self.findings = {d.leak_type: d.detect(self.state) for d in detectors}
        if batch_col is not None:
            self.findings["batch_confounding"] = batch_confounding(self.state, batch_col)
        self.settings["near_ratio"] = near_ratio
        self.settings["temporal_gap"] = temporal_gap
        self.settings["batch_col"] = batch_col
        self.settings["date_format"] = date_format
        return list(self.findings.values())

    def confirm_proxies(self, columns) -> None:
        """Record which flagged target-proxy columns the user wants to drop."""
        detector = self.detectors.get("target_proxy")
        if detector is None:
            if columns:
                raise InputError("Target proxies can only be dropped in retrain mode, after detect().")
            return
        unknown = [c for c in columns if c not in self.state.feature_columns]
        if unknown:
            raise InputError(f"Not feature columns: {', '.join(unknown)}.")
        detector.confirmed = list(columns)
        self.settings["confirmed_proxies"] = list(columns)

    def _players(self):
        if not self.findings:
            self.detect()
        active = []
        for name, detector in self.detectors.items():
            if name == "target_proxy":
                if detector.confirmed:
                    active.append(detector)
            elif self.findings[name].detected:
                active.append(detector)
        return make_players(active, self.mode)

    def _predict(self, model: str):
        if self.predictions is None:
            return lambda state: fit_predict(state, self.task, model)
        supplied = self.predictions
        return lambda state: supplied.subset(np.isin(supplied.rows, state.test_idx))

    def bootstrap_units(self, unit: str = "auto"):
        """Group labels for the bootstrap and their name, or (None, "rows").

        With "auto", the group column is used when one was given, else the hidden ID
        when one was found, else single rows. "groups" insists on groups.
        """
        if unit not in ("auto", "rows", "groups"):
            raise InputError("The bootstrap unit must be 'auto', 'rows' or 'groups'.")
        if unit == "rows":
            return None, "rows"
        if self.state.group_col:
            return self.state.data[self.state.group_col].astype(str).to_numpy(), self.state.group_col
        hidden = self.findings.get("hidden_groups")
        if hidden is not None and hidden.detected:
            labels = self.detectors["hidden_groups"].labels(self.state)
            return labels, " + ".join(hidden.details["key_columns"])
        if unit == "groups":
            raise InputError("Resampling by groups needs a group column or a detected hidden ID.")
        return None, "rows"

    def quantify(self, metric: str = "auto", n_boot: int = 2000, n_repeats: int = 5,
                 model: str = "boosting", ci_unit: str = "auto", ci_method: str = "bca", progress=None,
                 cancel=None) -> AuditResult:
        """Score every combination of fixes, split the inflation, and add confidence intervals.

        The bootstrap resamples whole groups when there is a group column or a hidden ID
        (`ci_unit`), and draws each class separately for classification. Seed repeats
        re-run the game with other seeds to show split-to-split variation; they only apply
        in retrain mode. With both, the main interval pools the bootstrap draws of every
        repeat (percentile), and the single-split interval is kept beside it. `ci_method`
        sets the single-split interval: "bca" (default) or "percentile".
        """
        if ci_method not in ("bca", "percentile"):
            raise InputError("The interval method must be 'bca' or 'percentile'.")
        m = get_metric(metric, self.task)
        if self.mode == "predictions" and m.needs_proba and self.predictions.proba is None:
            raise InputError(f"The metric '{m.name}' needs a 'score' column in the predictions file.")
        players = self._players()
        predict = self._predict(model)

        game = run_game(self.state, players, predict, m, scaled_progress(progress, 0.0, 0.5), cancel)

        units, unit_name = self.bootstrap_units(ci_unit)
        stratify = self.task != "regression"
        boot = None
        if n_boot:
            boot = bootstrap_game(game, m, self.state, n_boot, units=units, unit_name=unit_name,
                                  progress=scaled_progress(progress, 0.5, 0.8), cancel=cancel,
                                  method=ci_method, stratify=stratify)

        baseline = None
        if self.mode == "predictions":
            baseline = random_removal_baseline(game, m, self.state)

        repeats = None
        pooled = None
        if n_repeats and self.mode == "retrain" and players:
            again = None
            if n_boot:
                def again(repeat_game, state):
                    # only the draws are pooled, and the pooled interval is percentile: no jackknife
                    return bootstrap_game(repeat_game, m, state, n_boot, units=units, unit_name=unit_name,
                                          cancel=cancel, method="percentile", stratify=stratify)
            repeats = seed_repeats(self.state, players, predict, m, n_repeats,
                                   scaled_progress(progress, 0.8, 1.0), cancel, bootstrap=again)
            if boot is not None and repeats.boots:
                pooled = pool([boot, *repeats.boots], game.players)

        warnings = list(self.warnings)
        if np.isnan(game.scores).any():
            warnings.append("Some combinations of fixes left too few test rows to score; their values are missing.")
        if boot and boot.n_boot and boot.n_skipped / boot.n_boot > 0.01:
            warnings.append("Over 1% of bootstrap samples could not be scored; the test set may be too small.")
        if boot is not None and units is not None:
            n_groups = len(np.unique(units[test_rows(game)]))
            if n_groups < MIN_TEST_GROUPS:
                warnings.append(f"Only {n_groups} groups of '{unit_name}' are in the corrected test set; "
                                "the interval is unreliable.")
        warnings += small_test_warnings(self.state, self.task, test_rows(game), units is not None)
        reported = m(self.predictions) if self.predictions is not None else None
        chance = chance_score(m, self.state.data[self.state.target].iloc[self.state.test_idx])
        if not np.isnan(game.corrected) and chance is not None:
            margin = m.gain(game.corrected, chance)
            if margin < 0:
                warnings.append(f"After the fixes, the model scores worse than a model with no skill "
                                f"({game.corrected:.3f} against {chance:.3f}).")
            elif margin < 0.02:
                warnings.append("After the fixes, the model is barely better than a model with no skill.")

        extra_scores = {}
        if self.mode == "retrain" and any(p.name == "oversampling" for p in players):
            final = self.corrected_state()
            if final.resample:
                extra_scores["corrected_without_oversampling"] = float(m(predict(replace(final, resample=None))))

        self.settings.update({"metric": m.name, "n_boot": n_boot, "n_repeats": n_repeats, "model": model})
        self.settings["ci_unit"] = ci_unit
        self.settings["ci_method"] = ci_method
        self.result = AuditResult(self.mode, self.task, m.name, reported, game, boot, baseline, repeats,
                                  dict(self.findings), warnings, chance, pooled, extra_scores)
        if progress is not None:
            progress(1.0, "Done")
        return self.result

    def corrected_state(self):
        """The data and split after every fix."""
        players = self._players()
        state = base_state(self.state, [p for p in players if p.kind != "test_filter"])
        for player in players:
            if player.kind == "test_filter":
                state = player.apply(state)
        return state

    def preprocessing_sensitivity(self, k: int = 20, n_boot: int = 500):
        """Leaky vs correct preprocessing on the corrected split (retrain mode only)."""
        if self.mode != "retrain":
            raise InputError("The preprocessing check needs retrain mode (no predictions file).")
        metric = get_metric(self.settings.get("metric", "auto"), self.task)
        model = self.settings.get("model", "boosting")
        self.sensitivity = preprocessing_sensitivity(self.corrected_state(), self.task, metric, k=k,
                                                     model=model, n_boot=n_boot)
        return self.sensitivity

    def export(self, folder, copy_inputs: bool = False) -> list[Path]:
        """Write report.json, environment.txt, reproduce.py, fixed_split.csv, safe_pipeline.py and model_info_sheet.md.

        The scripts find the input files relative to `folder`, so the export still works after
        the data and the folder are moved together. With `copy_inputs`, the input files are
        copied into `folder/inputs`, so the folder alone reproduces the audit.
        """
        from leakshap.io.repro import export_run

        if self.result is None:
            raise InputError("Run quantify() before exporting.")
        return export_run(self, Path(folder), copy_inputs=copy_inputs)


def as_path(value):
    """The absolute path of a file, or None for data passed in memory."""
    if isinstance(value, (str, Path)) and Path(str(value)).suffix:
        return str(Path(value).resolve())
    if isinstance(value, pd.DataFrame):
        return None
    return value
