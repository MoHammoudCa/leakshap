from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np
import pandas as pd

from leakdeflator.core.detectors import (
    ColumnDropDetector,
    ExactDuplicateDetector,
    batch_confounding,
    GroupLeakageDetector,
    HiddenGroupDetector,
    IdLeakageDetector,
    MissingnessProxyDetector,
    NearDuplicateDetector,
    OversamplingDetector,
    TargetEncodingDetector,
    TargetProxyDetector,
    TemporalLeakageDetector,
)
from leakdeflator.core.errors import AuditCancelled, InputError
from leakdeflator.core.evaluate import chance_score, detect_task, fit_predict, get_metric
from leakdeflator.core.game import GameResult, base_state, make_players, run_game, step
from leakdeflator.core.sensitivity import StepEffect, effect_sentence, preprocessing_sensitivity, step_effect
from leakdeflator.core.uncertainty import (
    bootstrap_game,
    paired_difference,
    pool,
    random_removal_baseline,
    score_interval,
    seed_repeats,
    test_rows,
)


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


# leaks that sit in one column; a column is given to the first of these checks that flags it
COLUMN_LEAKS = ("target_encoding", "id_leakage", "missingness_proxy", "target_proxy")

ESTIMANDS = {
    "own_work": "own work: a reference model retrained after every fix",
    "reviewer_filter": "reviewer-filter: the authors' predictions, scored on the test rows that survive the fixes "
                       "(no retraining)",
    "reviewer_surrogate": "reviewer-surrogate: a stand-in model trained on the authors' split; the scores describe "
                          "this stand-in model, not the authors' model",
}
REPORTED_BOUNDS = {"roc_auc": (0.0, 1.0), "accuracy": (0.0, 1.0), "balanced_accuracy": (0.0, 1.0), "f1": (0.0, 1.0),
                   "r2": (None, 1.0), "mae": (0.0, None), "rmse": (0.0, None)}
METRIC_ALIASES = {"auc": "roc_auc", "roc auc": "roc_auc", "roc-auc": "roc_auc", "auroc": "roc_auc", "r²": "r2",
                  "r^2": "r2", "balanced accuracy": "balanced_accuracy", "f1 score": "f1", "f1-score": "f1"}


def reviewed_metric(name: str, task: str) -> str:
    """The metric a paper reports, as a LeakDeflator metric name ("auc" -> "roc_auc"); checked against the task."""
    key = str(name).strip().lower()
    return get_metric(METRIC_ALIASES.get(key, key), task).name


@dataclass
class ReviewInfo:
    """The score a paper reports, as the reviewer typed it (reviewer mode)."""

    reported: float
    reported_text: str
    metric: str

    @classmethod
    def parse(cls, value, metric: str) -> ReviewInfo:
        """Read "0.97", "97.3%" or a number; the text keeps the decimals for the rounding range."""
        text = value.strip() if isinstance(value, str) else repr(float(value))
        number = text[:-1].strip() if text.endswith("%") else text
        try:
            reported = float(Decimal(number))
        except (InvalidOperation, ValueError):
            raise InputError(f"The reported score must be a number, such as 0.97 or 97%, not '{text}'.") from None
        if not math.isfinite(reported):
            raise InputError(f"The reported score must be a finite number, not '{text}'.")
        if text.endswith("%"):
            reported /= 100
        low, high = REPORTED_BOUNDS.get(metric, (None, None))
        if (low is not None and reported < low) or (high is not None and reported > high):
            limits = (f"between {low:g} and {high:g}" if low is not None and high is not None
                      else f"at most {high:g}" if high is not None else f"at least {low:g}")
            raise InputError(f"A reported {metric} of {text} is impossible: it must be {limits}.")
        return cls(reported, text, metric)

    @property
    def reported_range(self) -> tuple[float, float]:
        """The values that round to the reported number: 0.97 covers 0.965 to 0.975."""
        percent = self.reported_text.endswith("%")
        number = self.reported_text[:-1].strip() if percent else self.reported_text
        half = 0.5 * 10.0 ** Decimal(number).as_tuple().exponent
        if percent:
            half /= 100
        return (self.reported - half, self.reported + half)


@dataclass
class ProxySideCheck:
    """Effect of confirmed target proxies on a stand-in model (reviewer-filter), outside the Shapley game."""

    columns: list
    metric: str
    model: str
    with_proxies: float
    without_proxies: float
    delta: float
    delta_ci: tuple
    label: str = "stand-in model trained on the authors' split, outside the Shapley attribution"
    what: str = "Target proxies"   # "Flagged features" when an ID or an emptiness column is among them

    def to_dict(self) -> dict:
        return json_safe({"columns": self.columns, "metric": self.metric, "model": self.model,
                          "with_proxies": self.with_proxies, "without_proxies": self.without_proxies,
                          "delta": self.delta, "delta_ci95": list(self.delta_ci), "label": self.label})


@dataclass
class ConsistencyCheck:
    """Does the reported score fit the score the shared predictions reproduce?"""

    status: str                      # "consistent", "not_reproduced" or "not_checked"
    reported_text: str
    reported_range: tuple
    reproduced: float | None
    interval: tuple | None
    message: str

    def to_dict(self) -> dict:
        return json_safe({"status": self.status, "reported": self.reported_text,
                          "reported_range": list(self.reported_range), "reproduced": self.reproduced,
                          "interval95": list(self.interval) if self.interval is not None else None,
                          "message": self.message})


def check_consistency(review: ReviewInfo, reproduced, interval, estimand: str) -> ConsistencyCheck:
    """Compare the reported number's rounding range with the reproduced score's 95% interval.

    Consistent when they overlap. Without the authors' predictions (reviewer-surrogate)
    nothing is checked: a stand-in model cannot reproduce their score. Without an
    interval (no bootstrap), the reproduced score itself is used.
    """
    low, high = review.reported_range
    name = f"{review.metric} {review.reported_text}"
    if estimand != "reviewer_filter" or reproduced is None:
        return ConsistencyCheck("not_checked", review.reported_text, (low, high), None, None,
                                f"The reported {name} was not checked: without the authors' predictions, a "
                                f"stand-in model cannot reproduce their score.")
    if interval is None or any(math.isnan(v) for v in interval):
        interval = (reproduced, reproduced)
    lo, hi = interval
    found = f"reproduced {reproduced:.3f}, 95% interval {lo:.3f} to {hi:.3f}"
    if low <= hi and lo <= high:
        return ConsistencyCheck("consistent", review.reported_text, (low, high), reproduced, (lo, hi),
                                f"The reported {name} is consistent with the shared predictions ({found}).")
    return ConsistencyCheck("not_reproduced", review.reported_text, (low, high), reproduced, (lo, hi),
                            f"The reported {name} could not be reproduced from the shared predictions ({found}); "
                            f"the leakage analysis below is about the shared predictions.")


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


def emptied_warning(n_test: int, mode: str) -> str:
    """The fixes took out every test row: say so plainly, and what can still estimate the corrected score."""
    text = f"The fixes remove every test row ({n_test}), so the corrected score and the inflation cannot be computed"
    if mode == "predictions":
        return (text + " from the predictions file. Without the predictions file, a stand-in model trained on a "
                "corrected split can estimate them.")
    return text + "."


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
    reproduced: float | None
    game: GameResult
    bootstrap: object = None
    baseline: object = None
    repeats: object = None
    findings: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    chance: float | None = None
    pooled: object = None
    extra_scores: dict = field(default_factory=dict)
    estimand: str = "own_work"
    review: object = None
    consistency: object = None
    script: dict | None = None      # what reading the user's script found, when one was given

    @property
    def reported(self) -> float | None:
        """The score the paper reports (reviewer mode), else None."""
        return self.review.reported if self.review is not None else None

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
        def num(value, signed=False):
            return "n/a" if value is None or math.isnan(value) else f"{value:+.3f}" if signed else f"{value:.3f}"

        line = (f"{self.metric}: leaky {num(self.leaky)} -> corrected {num(self.corrected)}; "
                f"inflation {num(self.inflation, True)}")
        main = self.interval
        if main and not math.isnan(main.inflation_ci[0]):
            lo, hi = main.inflation_ci
            line += f" [95% CI {lo:+.3f} to {hi:+.3f}]"
        lines = [line, f"Estimand: {ESTIMANDS[self.estimand]}."]
        if self.consistency is not None and self.consistency.status == "not_reproduced":
            lines.insert(0, self.consistency.message)
        if self.review is not None:
            lines.append(f"Reported score (paper): {self.review.reported_text} ({self.metric}).")
        if self.consistency is not None and self.consistency.status != "not_reproduced":
            lines.append(self.consistency.message)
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
        if self.reproduced is not None:
            lines.append(f"Reproduced score from the predictions file: {self.reproduced:.3f}")
        for name, value in sorted(self.shapley.items(), key=lambda item: -abs(item[1])):
            lines.append(f"  {name:<18} {num(value, True)}")
        best = self.game.smallest_fix_set()
        if best is not None and len(best["fixes"]) < len(self.shapley):
            lines.append(f"Fixing only {' and '.join(best['fixes'])} removes {best['share_removed']:.0%} of the inflation.")
        if self.baseline is not None:
            where = "beyond" if self.baseline.significant else "within"
            lines.append(f"Change is {where} what random removal of {self.baseline.n_removed} rows gives "
                         f"(p = {self.baseline.p_value:.3f}).")
        for warning in self.warnings:
            lines.append(f"Warning: {warning}")
        if self.script is not None:
            lines.append(script_summary(self.script))
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """Everything as a JSON-friendly dictionary."""
        boot = self.interval
        result = {
            "mode": self.mode,
            "estimand": self.estimand,
            "task": self.task,
            "metric": self.metric,
            "scores": {"reported": self.reported, "reproduced": self.reproduced, "leaky": self.leaky,
                       "corrected": self.corrected, "chance": self.chance, **self.extra_scores},
            "consistency": self.consistency.to_dict() if self.consistency is not None else None,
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
        if self.script is not None:
            result["script"] = self.script
        return json_safe(result)


def skipped_sentence(cells: list) -> str:
    """Which notebook cells were not read, in one sentence (empty when all were)."""
    if not cells:
        return ""
    if len(cells) == 1:
        return f"Cell {cells[0]} is not valid Python and was skipped."
    listed = ", ".join(str(c) for c in cells[:-1]) + f" and {cells[-1]}"
    return f"Cells {listed} are not valid Python and were skipped."


def script_summary(script: dict) -> str:
    """One line per leak read from the script, for the text summary."""
    findings = script["findings"]
    skipped = skipped_sentence(script.get("skipped_cells", []))
    if not findings:
        return f"Script {script['file']}: no leak found in the code." + (f"\n  {skipped}" if skipped else "")
    lines = [f"Script {script['file']}: {sum(f['level'] == 'found' for f in findings)} found, "
             f"{sum(f['level'] == 'possible' for f in findings)} possible."]
    if skipped:
        lines.append(f"  {skipped}")
    for f in findings:
        mark = "!" if f["level"] == "found" else "?"
        lines.append(f"  {mark} {script['where'].get(str(f['line']), 'line ' + str(f['line']))}: {f['title']} "
                     f"({f['evidence']}). {f['message']}")
        if "effect" in f:
            lines.append("      " + effect_sentence(f["effect"]))
    return "\n".join(lines)


class Audit:
    """One audit of one dataset and split: load, detect, confirm, quantify, export."""

    def __init__(self, state, predictions=None, task=None, warnings=(), sources=None, review_info=None) -> None:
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
        self.review_info = review_info
        self.proxy_check = None
        self.script_findings = []        # leaks read from the user's script, joined with the data findings
        self.script_only_in_data = []    # data leaks that no line of the script explains
        self.script_places = {}          # line -> "line 12" or "cell 3, line 2"
        self.script_skipped = []         # notebook cells that are not valid Python and were not read
        self.script_effects = []         # what the S1 to S3 leaks of the script did to the score
        self._effect_of = {}             # (rule, step) -> StepEffect

    @classmethod
    def from_files(cls, data, split, target, predictions=None, group_col=None, time_col=None,
                   id_col=None, seed: int = 42, task=None, positive_label=None, script=None) -> Audit:
        """Load the data, the split and (optionally) a predictions file.

        `script` is the .py file or notebook that produced the result. It is read for leaks
        that only the code shows; it is never run.
        """
        from leakdeflator.io.loaders import file_sha256, load_data, load_predictions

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
        if script is not None:
            from leakdeflator.script import read

            read(script).tree()     # a script that cannot be read is reported now, not after the detection
            sources["script"] = as_path(script)
        sources["sha256"] = {key: file_sha256(sources[key]) for key in ("data", "split", "predictions", "script")
                             if isinstance(sources.get(key), str) and Path(sources[key]).is_file()}
        return cls(state, preds, task, loaded.warnings, sources)

    @classmethod
    def review(cls, data, split, target, reported, reported_metric, predictions=None, group_col=None,
               time_col=None, id_col=None, seed: int = 42, task=None, positive_label=None, script=None) -> Audit:
        """Load someone else's files to check the score their paper reports (reviewer mode).

        With their predictions the estimand is reviewer-filter (their predictions, scored
        on the test rows that survive the fixes); without them it is reviewer-surrogate
        (a stand-in model trained on their split). `reported` is the number as written
        ("0.97", "97.3%"); `reported_metric` is its metric ("auc", "accuracy", "r2", ...).
        """
        audit = cls.from_files(data, split, target, predictions=predictions, group_col=group_col, time_col=time_col,
                               id_col=id_col, seed=seed, task=task, positive_label=positive_label, script=script)
        audit.review_info = ReviewInfo.parse(reported, reviewed_metric(reported_metric, audit.task))
        audit.sources["reported"] = audit.review_info.reported_text
        audit.sources["reported_metric"] = audit.review_info.metric
        return audit

    @property
    def estimand(self) -> str:
        """What the scores estimate: "own_work", "reviewer_filter" or "reviewer_surrogate"."""
        if self.predictions is not None:
            return "reviewer_filter"
        return "reviewer_surrogate" if self.review_info is not None else "own_work"

    @property
    def mode(self) -> str:
        """"predictions" when a predictions file was given (no retraining), else "retrain"."""
        return "predictions" if self.predictions is not None else "retrain"

    def detect(self, near_ratio: float | None = None, temporal_gap: float = 0.0, batch_col=None,
               date_format: str | None = None, progress=None, cancel=None) -> list:
        """Run every detector that applies. No model is trained here.

        `near_ratio` is how close a test row must be to a training row to count as a near
        copy, as a share of the usual distance between training rows. Left out, it is 0.10
        with six or more numeric features and 0.05 with fewer; the one used is kept in
        `settings`, so a saved audit is repeated with the same bar.

        `batch_col` (a site, plate or study column) adds a confounding check that is
        reported but not fixed. `date_format` (such as "%d/%m/%Y") says how the time
        column's text dates are written; without it, ISO dates are read first and
        day/month or month/day is decided from the data.

        `progress(fraction, message)` is called after each check and `cancel` (a
        `threading.Event`) is checked before each one, as in `quantify`; a set event raises
        `AuditCancelled`. Neither changes what is found.
        """
        if batch_col is not None and batch_col not in self.state.data.columns:
            raise InputError(f"The batch column '{batch_col}' is not in the data.")
        # The bar is settled once, on the data as given. Later steps drop columns, and the
        # near-copy fix must keep removing the rows that were reported here.
        near = NearDuplicateDetector(ratio=near_ratio)
        near.ratio = near.ratio_for(self.state)
        detectors = [ExactDuplicateDetector(), near]
        if self.state.group_col:
            detectors.append(GroupLeakageDetector())
        else:
            detectors.append(HiddenGroupDetector())
        if self.state.time_col:
            detectors.append(TemporalLeakageDetector(gap=temporal_gap, date_format=date_format))
        if self.task != "regression":
            detectors.append(OversamplingDetector())
        # A column gets one explanation. These run in order, and each leaves out the columns
        # an earlier one claimed: an encoding, then an identifier, then emptiness, then a proxy.
        # In reviewer-filter they are flagged for the side check; they cannot join the game there.
        encoding = TargetEncodingDetector()
        detectors += [encoding, IdLeakageDetector(confirmed=[]),
                      MissingnessProxyDetector(confirmed=[]), TargetProxyDetector(confirmed=[])]
        for detector in detectors:
            detector.task = self.task

        # The encoding check runs first: an encoded column is the same for every row of a category,
        # and the hidden-group check must not read that as one entity measured several times.
        encoded = encoding.detect(self.state)
        derived = frozenset(encoded.details["flagged"]) | frozenset(encoded.details["built_correctly"])

        self.detectors = {d.leak_type: d for d in detectors}
        self.findings = {}
        claimed: set[str] = set()
        for done, detector in enumerate(detectors):
            if cancel is not None and cancel.is_set():
                raise AuditCancelled()
            if isinstance(detector, ColumnDropDetector):
                detector.exclude = frozenset(claimed)
            if isinstance(detector, HiddenGroupDetector):
                detector.ignore = derived
            finding = encoded if detector is encoding else detector.detect(self.state)
            self.findings[detector.leak_type] = finding
            if detector.leak_type in COLUMN_LEAKS:
                claimed.update(finding.details["flagged"])
            if progress is not None:
                progress((done + 1) / len(detectors), f"Checked {detector.leak_type.replace('_', ' ')} "
                                                     f"({done + 1} of {len(detectors)})")
        if batch_col is not None:
            self.findings["batch_confounding"] = batch_confounding(self.state, batch_col)
        self.settings["near_ratio"] = near.ratio
        self.settings["temporal_gap"] = temporal_gap
        self.settings["batch_col"] = batch_col
        self.settings["date_format"] = date_format
        if self.sources.get("script"):
            self.read_script()
        return list(self.findings.values())

    def read_script(self, script=None) -> list:
        """Read the script for leaks and join them with the data findings. Call `detect` first.

        Returns the linked findings (`leakdeflator.script.Linked`). They are reported, not fixed:
        the fix is in the user's code, and LeakDeflator does not run or change it.
        """
        from leakdeflator.script import check, link, only_in_the_data

        if script is not None:
            self.sources["script"] = as_path(script)
        if not self.sources.get("script"):
            raise InputError("No script was given to read.")
        if not self.findings:
            raise InputError("Run detect() before reading the script, so its findings can be joined with the data.")
        from leakdeflator.script import read

        source = read(self.sources["script"])
        found = check(self.sources["script"], columns=list(self.state.data.columns), target=self.state.target)
        self.script_findings = link(found, self)
        self.script_only_in_data = only_in_the_data(found, self)
        self.script_places = {str(f.finding.line): source.where(f.finding.line) for f in self.script_findings}
        self.script_skipped = list(source.skipped)
        self.script_effects, self._effect_of = [], {}
        return self.script_findings

    def measure_script_leaks(self, metric: str = "auto", model: str = "boosting", n_boot: int = 500) -> list:
        """What the preprocessing leaks of the script (S1 to S3) did to the score. Call `read_script` first.

        Each step the script fitted too early is run both ways on the corrected split with the reference
        model: as the script did, and fitted on training rows only. The script itself is not run; the tool's
        own step of the same kind stands in for it. Returns one `StepEffect` per kind of step.
        """
        m = get_metric(metric, self.task)
        self.script_effects, self._effect_of = [], {}
        state = None
        for linked in self.script_findings:
            found = linked.finding
            key = (found.rule, found.step)
            if found.step is None or found.level != "found" or key in self._effect_of:
                continue
            if self.mode != "retrain":
                effect = StepEffect(found.rule, found.step, None, False,
                                    reason="A predictions file was given, so there is no model the tool can "
                                           "train again with the step fitted correctly.")
            else:
                try:
                    state = self.corrected_state() if state is None else state
                    effect = step_effect(state, self.task, m, found.rule, found.step, model=model, n_boot=n_boot)
                except Exception as error:      # a number that cannot be computed must not stop the audit
                    effect = StepEffect(found.rule, found.step, None, False,
                                        reason=f"The measurement failed ({type(error).__name__}: {error}).")
            self._effect_of[key] = effect
            self.script_effects.append(effect)
        return self.script_effects

    def script_report(self) -> dict | None:
        """The script findings as a dictionary, or None when no script was read."""
        if not self.sources.get("script"):
            return None
        findings = []
        for linked in self.script_findings:
            entry = linked.to_dict()
            effect = self._effect_of.get((linked.finding.rule, linked.finding.step))
            if effect is not None and linked.finding.level == "found":
                entry["effect"] = effect.to_dict()
            findings.append(entry)
        return {"file": Path(self.sources["script"]).name,
                "findings": findings,
                "where": dict(self.script_places),
                "skipped_cells": list(self.script_skipped),
                "only_in_the_data": list(self.script_only_in_data)}

    def confirm_proxies(self, columns) -> None:
        """Record which flagged columns the user wants to drop.

        The columns may come from the target-proxy, the ID-leakage or the missingness
        check; each goes to the detector that flagged it. A feature no check flagged is
        treated as a target proxy, as before.
        """
        confirmable = self.confirmable()
        if "target_proxy" not in confirmable:
            if columns:
                raise InputError("Run detect() before confirming target proxies.")
            return
        unknown = [c for c in columns if c not in self.state.feature_columns]
        if unknown:
            raise InputError(f"Not feature columns: {', '.join(unknown)}.")
        owner = {c: name for name in confirmable for c in self.findings[name].details.get("flagged", [])}
        for name, detector in confirmable.items():
            detector.confirmed = [c for c in columns if owner.get(c, "target_proxy") == name]
        self.settings["confirmed_proxies"] = list(columns)
        self.proxy_check = None  # a side check belongs to the columns it was run with

    def confirmable(self) -> dict:
        """The detectors whose flagged columns wait for the user's confirmation."""
        return {name: d for name, d in self.detectors.items() if isinstance(d, ColumnDropDetector)}

    def flagged_columns(self) -> dict[str, str]:
        """Every column waiting for confirmation, with the leak type that flagged it."""
        return {c: name for name in self.confirmable() for c in self.findings[name].details.get("flagged", [])}

    def confirmed_columns(self) -> list[str]:
        """The columns the user confirmed, over all the checks that ask for confirmation."""
        return [c for d in self.confirmable().values() for c in (d.confirmed or [])]

    def _players(self):
        if not self.findings:
            self.detect()
        active = []
        for name, detector in self.detectors.items():
            if isinstance(detector, ColumnDropDetector):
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
                 cancel=None, measure_script: bool = True) -> AuditResult:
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
        if self.review_info is not None:
            wanted = self.review_info.metric
            if metric not in ("auto", wanted) and reviewed_metric(metric, self.task) != wanted:
                raise InputError(f"A review is scored with the reported metric ({wanted}); leave the metric "
                                 f"as 'auto' or use '{wanted}'.")
            metric = wanted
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
        if len(test_rows(game)) == 0:
            # one plain warning instead of the small-test-set ones below, which all follow from it
            warnings.append(emptied_warning(len(self.state.test_idx), self.mode))
        else:
            if np.isnan(game.scores).any():
                warnings.append("Some combinations of fixes left too few test rows to score; their values are "
                                "missing.")
            if boot and boot.n_boot and boot.n_skipped / boot.n_boot > 0.01:
                warnings.append("Over 1% of bootstrap samples could not be scored; the test set may be too small.")
            if boot is not None and units is not None:
                n_groups = len(np.unique(units[test_rows(game)]))
                if n_groups < MIN_TEST_GROUPS:
                    warnings.append(f"Only {n_groups} groups of '{unit_name}' are in the corrected test set; "
                                    "the interval is unreliable.")
            warnings += small_test_warnings(self.state, self.task, test_rows(game), units is not None)
        reproduced = m(self.predictions) if self.predictions is not None else None
        consistency = None
        if self.review_info is not None:
            interval = boot.leaky_ci if boot is not None else None
            if reproduced is not None and n_boot and (interval is None or any(math.isnan(v) for v in interval)):
                # no round of the game could be scored (the fixes left no usable test set): bootstrap the
                # reproduced score on its own, with the same units, classes and number of rounds
                interval = score_interval(m, self.predictions, self.state, units, n_boot, stratify=stratify)
            consistency = check_consistency(self.review_info, reproduced, interval, self.estimand)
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
        if measure_script and self.script_findings:
            self.measure_script_leaks(metric=m.name, model=model, n_boot=min(n_boot, 500))
        self.result = AuditResult(self.mode, self.task, m.name, reproduced, game, boot, baseline, repeats,
                                  dict(self.findings), warnings, chance, pooled, extra_scores,
                                  estimand=self.estimand, review=self.review_info, consistency=consistency,
                                  script=self.script_report())
        if progress is not None:
            progress(1.0, "Done")
        return self.result

    def corrected_state(self, trace=None):
        """The data and split after every fix; `trace(player, how, before, after)` sees each step."""
        players = self._players()
        state = base_state(self.state, [p for p in players if p.kind != "test_filter"], trace)
        for player in players:
            if player.kind == "test_filter":
                state = step(player, "apply", state, trace)
        return state

    def removed_rows(self):
        """The rows the fixes take out: row_id, split_before (in the original split), reason and detail.

        The corrected state is rebuilt one fix at a time in the game's order; a row is listed
        under the first fix that removed it.
        """
        from leakdeflator.core.removed import removed_rows

        return removed_rows(self)

    def proxy_side_check(self, n_boot: int = 2000, model: str | None = None) -> ProxySideCheck:
        """Reviewer-filter: the confirmed target proxies' effect on a stand-in model.

        The authors' predictions cannot show what dropping a feature changes, so a stand-in
        model is trained on their split with and without the confirmed columns, and the
        difference is reported with a paired bootstrap interval. It is labelled as a
        stand-in result and never enters the Shapley game.
        """
        if self.estimand != "reviewer_filter":
            raise InputError("The proxy side check is for reviews with a predictions file; elsewhere confirmed "
                             "proxies are part of the Shapley attribution.")
        confirmed = self.confirmed_columns()
        if not confirmed:
            raise InputError("Confirm the target proxies to check first (confirm_proxies).")
        name = self.settings.get("metric") or (self.review_info.metric if self.review_info else "auto")
        metric = get_metric(name, self.task)
        model = model or self.settings.get("model", "boosting")
        with_proxies = fit_predict(self.state, self.task, model)
        without = fit_predict(self.state.without_features(confirmed), self.task, model)
        units, _ = self.bootstrap_units(self.settings.get("ci_unit", "auto"))
        delta, delta_ci = paired_difference(metric, with_proxies, without, self.state, units, n_boot,
                                            stratify=self.task != "regression")
        only_proxies = confirmed == list(self.detectors["target_proxy"].confirmed or [])
        self.proxy_check = ProxySideCheck(confirmed, metric.name, model, metric(with_proxies),
                                          metric(without), delta, delta_ci,
                                          what="Target proxies" if only_proxies else "Flagged features")
        return self.proxy_check

    def preprocessing_sensitivity(self, k: int = 20, n_boot: int = 500):
        """Leaky vs correct preprocessing on the corrected split (retrain mode only)."""
        if self.mode != "retrain":
            raise InputError("The preprocessing check needs retrain mode (no predictions file).")
        metric = get_metric(self.settings.get("metric", "auto"), self.task)
        model = self.settings.get("model", "boosting")
        self.sensitivity = preprocessing_sensitivity(self.corrected_state(), self.task, metric, k=k,
                                                     model=model, n_boot=n_boot)
        return self.sensitivity

    def export(self, folder, copy_inputs: bool | None = None) -> list[Path]:
        """Write report.html, report.json, environment.txt, reproduce.py, fixed_split.csv, safe_pipeline.py,
        model_info_sheet.md, cleaned_data.csv (the data without the rows the fixes remove) and
        removed_rows.csv (those rows and why).

        The scripts find the input files relative to `folder`, so the export still works after
        the data and the folder are moved together. With `copy_inputs`, the input files are
        copied into `folder/inputs` (each copy checked against its SHA-256), so the folder alone
        reproduces the audit; by default reviews copy them and own-work audits do not. A review
        also writes reviewer_report.md and reviewer_report.html. report.html explains the result in
        plain words and is the file to open first.

        If `folder` ends in .zip, everything is written into that one zip file instead: report.html
        at the top and the other files in files/. The list then holds only the zip.
        """
        from leakdeflator.io.repro import export_run, export_zip

        if self.result is None:
            raise InputError("Run quantify() before exporting.")
        if str(folder).lower().endswith(".zip"):
            return [export_zip(self, Path(folder), copy_inputs=copy_inputs)]
        return export_run(self, Path(folder), copy_inputs=copy_inputs)


def as_path(value):
    """The absolute path of a file, or None for data passed in memory."""
    if isinstance(value, (str, Path)) and Path(str(value)).suffix:
        return str(Path(value).resolve())
    if isinstance(value, pd.DataFrame):
        return None
    return value
