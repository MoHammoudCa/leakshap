"""The parts of the desktop interface that do not need Tkinter, so they can be tested anywhere."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from leakdeflator.core.audit import ESTIMANDS, Audit, AuditResult, ReviewInfo
from leakdeflator.core.detectors import ColumnDropDetector, suggest_group_columns
from leakdeflator.core.errors import InputError
from leakdeflator.core.evaluate import METRICS
from leakdeflator.core.game import ORDER
from leakdeflator.core.sensitivity import effect_sentence
from leakdeflator.io.loaders import read_table

NONE = "(none)"

LEAK_LABELS = {
    "exact_duplicates": "Exact duplicates",
    "near_duplicates": "Near-duplicates",
    "group_leakage": "Group leakage",
    "hidden_groups": "Hidden groups",
    "temporal_leakage": "Temporal leakage",
    "target_proxy": "Target proxies",
    "id_leakage": "ID leakage",
    "missingness_proxy": "Missingness proxy",
    "target_encoding": "Target encoding before the split",
    "oversampling": "Oversampling before the split",
    "batch_confounding": "Batch confounding",
}

# Why a column is on the confirmation list, shown beside its name.
FLAG_REASONS = {
    "target_proxy": "predicts the target alone",
    "id_leakage": "ID column",
    "missingness_proxy": "empty cells",
}

METRIC_CHOICES = ["auto", *METRICS]
REPORTED_METRIC_CHOICES = list(METRICS)
MODEL_CHOICES = ["boosting", "linear"]
CI_METHOD_CHOICES = ["bca", "percentile"]


def label(leak_type: str) -> str:
    """A readable name for a leakage type."""
    return LEAK_LABELS.get(leak_type, leak_type.replace("_", " ").capitalize())


def optional(value):
    """Turn an empty choice or "(none)" into None."""
    if value is None:
        return None
    value = str(value).strip()
    return None if value in ("", NONE) else value


@dataclass
class TableInfo:
    """What the form needs to know about a data file."""

    columns: list[str]
    n_rows: int
    split_guess: str | None


def inspect_table(path) -> TableInfo:
    """Read a data file and guess which column holds the split."""
    frame = read_table(path)
    columns = list(frame.columns)
    split_guess = next((c for c in columns if c.lower() in ("split", "set", "fold", "partition")), None)
    return TableInfo(columns, len(frame), split_guess)


def group_suggestions(path, target: str) -> list[str]:
    """Columns that look like entity IDs (patients, users, ...), best first."""
    frame = read_table(path)
    if target not in frame.columns:
        return []
    return suggest_group_columns(frame, target)


@dataclass
class AuditRequest:
    """Everything the form collects before an audit starts."""

    data_path: str
    target: str
    split_column: str | None = None
    split_file: str | None = None
    group_col: str | None = None
    time_col: str | None = None
    id_col: str | None = None
    batch_col: str | None = None
    date_format: str | None = None
    predictions_path: str | None = None
    script_path: str | None = None
    seed: int = 42
    metric: str = "auto"
    model: str = "boosting"
    n_boot: int = 2000
    n_repeats: int = 5
    ci_method: str = "bca"
    review: bool = False
    reported_text: str | None = None
    reported_metric: str | None = None

    def validate(self) -> None:
        """Raise InputError with a plain message when the form is incomplete."""
        if not self.data_path:
            raise InputError("Choose a data file.")
        if not Path(self.data_path).exists():
            raise InputError(f"Data file not found: {self.data_path}")
        if not self.target:
            raise InputError("Choose the target column.")
        if bool(self.split_column) == bool(self.split_file):
            raise InputError("Give the split either as a column of the data file or as a separate split file.")
        if self.split_file and not Path(self.split_file).exists():
            raise InputError(f"Split file not found: {self.split_file}")
        if self.predictions_path and not Path(self.predictions_path).exists():
            raise InputError(f"Predictions file not found: {self.predictions_path}")
        roles = {"target": self.target, "split": self.split_column, "group": self.group_col,
                 "time": self.time_col, "ID": self.id_col, "batch": self.batch_col}
        used = {}
        for role, column in roles.items():
            if column is None:
                continue
            if column in used:
                raise InputError(f"The column '{column}' is chosen as both the {used[column]} and the {role} column.")
            used[column] = role
        if self.n_boot < 0 or self.n_repeats < 0:
            raise InputError("The numbers of bootstrap samples and seed repeats cannot be negative.")
        if self.metric not in METRIC_CHOICES:
            raise InputError(f"Unknown metric '{self.metric}'.")
        if self.model not in MODEL_CHOICES:
            raise InputError(f"Unknown model '{self.model}'.")
        if self.ci_method not in CI_METHOD_CHOICES:
            raise InputError(f"Unknown interval method '{self.ci_method}': choose bca or percentile.")
        if self.date_format is not None and "%" not in self.date_format:
            raise InputError(f"Write the date format with codes such as %d/%m/%Y (day/month/year), "
                             f"not '{self.date_format}'.")
        if self.review:
            if not (self.reported_text or "").strip():
                raise InputError("Enter the reported score as the paper writes it, such as 0.97 or 97%.")
            if self.reported_metric not in REPORTED_METRIC_CHOICES:
                raise InputError("Choose the metric of the reported score.")
            ReviewInfo.parse(self.reported_text, self.reported_metric)  # a plain message when it is not a number
            if self.metric not in ("auto", self.reported_metric):
                raise InputError(f"A review is scored with the reported metric ({self.reported_metric}); "
                                 f"set the metric option to auto.")


def build_audit(request: AuditRequest) -> Audit:
    """Load the files named in the form."""
    request.validate()
    common = dict(split=request.split_column or request.split_file, target=request.target,
                  predictions=request.predictions_path, group_col=request.group_col, time_col=request.time_col,
                  id_col=request.id_col, seed=request.seed, script=request.script_path)
    if request.review:
        return Audit.review(request.data_path, reported=request.reported_text.strip(),
                            reported_metric=request.reported_metric, **common)
    return Audit.from_files(request.data_path, **common)


def estimand_hint(review: bool, has_predictions: bool) -> str:
    """What the scores will describe, shown under the reviewer fields before the audit starts."""
    if review and has_predictions:
        return "Their predictions, filtered: the authors' predictions are scored on the test rows that survive the fixes."
    if review:
        return ("Stand-in model: without their predictions, a reference model is trained on their split; the scores "
                "describe that model, not theirs.")
    if has_predictions:
        return "Your predictions, filtered: scored on the test rows that survive the fixes (no retraining)."
    return "Own work: LeakDeflator's reference model is retrained after every fix."


def estimand_text(result: AuditResult) -> str:
    """The estimand line at the top of the results."""
    return f"Estimand: {ESTIMANDS[result.estimand]}."


def verdict(result: AuditResult) -> tuple[str, str]:
    """The reproduction check of a review and its status ("" for own work)."""
    check = result.consistency
    if result.review is None or check is None:
        return "", ""
    return check.message, check.status


def proxy_check_text(check) -> str:
    """The stand-in model's proxy check in one paragraph."""
    low, high = check.delta_ci
    return (f"{check.what} ({', '.join(check.columns)}), {check.label}: {check.metric} {fmt(check.with_proxies)} "
            f"with them, {fmt(check.without_proxies)} without; difference {fmt(check.delta, True)} "
            f"(95% interval {fmt(low, True)} to {fmt(high, True)}).")


def finding_rows(findings) -> list[tuple[str, str, str, str]]:
    """One row per finding: type, status, rows affected, message."""
    rows = []
    for finding in findings:
        if finding.leak_type == "batch_confounding":
            status = "Reported" if finding.detected else "No"
        else:
            status = "Yes" if finding.detected else "No"
        affected = str(finding.n_affected) if finding.detected else ""
        rows.append((label(finding.leak_type), status, affected, finding.message))
    return rows


def script_rows(audit: Audit) -> list[tuple[str, str, str, str]]:
    """The leaks read from the script, as rows of the findings table: what, status, where, message."""
    rows = []
    for linked in audit.script_findings:
        found = linked.finding
        where = audit.script_places.get(str(found.line), f"line {found.line}")
        status = "Yes" if found.level == "found" else "Possible"
        message = f"{found.message} {found.fix} ({linked.evidence})"
        effect = audit._effect_of.get((found.rule, found.step)) if found.level == "found" else None
        if effect is not None:
            message += " " + effect_sentence(effect.to_dict())
        rows.append((f"Script: {found.title}", status, where, message))
    if audit.sources.get("script") and not rows:
        rows.append(("Script", "No", "", "No leak was found in the code."))
    return rows


def flagged_columns(audit: Audit) -> list[tuple[str, str]]:
    """Every column waiting for the user's confirmation, with the reason it was flagged."""
    return [(column, FLAG_REASONS.get(leak, label(leak))) for column, leak in audit.flagged_columns().items()]


def flagged_proxies(audit: Audit) -> list[str]:
    """The names of the flagged columns (target proxies, ID columns and columns whose emptiness tells the target)."""
    return [column for column, _ in flagged_columns(audit)]


def planned_fixes(audit: Audit, ticked) -> list[str]:
    """The leaks that become players if the user confirms the `ticked` columns, in the order the fixes are applied.

    With a predictions file nothing is retrained, so a fix that drops or rebuilds a column
    cannot take part; those columns go to the stand-in check.
    """
    owner = audit.flagged_columns()
    confirmed = {owner.get(column, "target_proxy") for column in ticked}
    names = []
    for name, detector in audit.detectors.items():
        if audit.mode == "predictions" and not detector.supports_filter:
            continue
        if isinstance(detector, ColumnDropDetector):
            if name in confirmed:
                names.append(name)
        elif audit.findings[name].detected:
            names.append(name)
    return sorted(names, key=ORDER.index)


def active_fixes(audit: Audit) -> list[str]:
    """The leaks that will become players in the Shapley game, with the columns confirmed so far."""
    return planned_fixes(audit, audit.confirmed_columns())


def fmt(value, signed: bool = False) -> str:
    """A score with three decimals, or a dash when it is missing."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    return f"{value:+.3f}" if signed else f"{value:.3f}"


def fmt_ci(ci, signed: bool = True) -> str:
    """A confidence interval as "[lo, hi]", or a dash."""
    if ci is None or any(v is None or math.isnan(v) for v in ci):
        return "–"
    return f"[{fmt(ci[0], signed)}, {fmt(ci[1], signed)}]"


def interval_text(result: AuditResult) -> str:
    """What the intervals resample, in a few words."""
    boot = result.interval
    if boot is None:
        return "No bootstrap"
    what = "test rows" if boot.unit == "rows" else f"groups of {boot.unit}"
    method = "BCa" if boot.methods.get("inflation", boot.method) == "bca" else "Percentile"
    if boot.scope == "pooled" and result.repeats is not None:
        return f"{method}, resampling {what}, pooled over {len(result.repeats.seeds) + 1} splits"
    return f"{method}, resampling {what}, this split only"


def headline(result: AuditResult) -> dict[str, str]:
    """The numbers at the top of the results page."""
    boot = result.interval
    single = result.bootstrap if result.pooled is not None else None
    return {
        "metric": result.metric,
        "mode": "Predictions file (no retraining)" if result.mode == "predictions" else "Retrain reference model",
        "reported": f"{result.review.reported_text} ({result.review.metric})" if result.review else "–",
        "reproduced": fmt(result.reproduced),
        "leaky": fmt(result.leaky) + (f"  {fmt_ci(boot.leaky_ci, False)}" if boot else ""),
        "corrected": fmt(result.corrected) + (f"  {fmt_ci(boot.corrected_ci, False)}" if boot else ""),
        "inflation": fmt(result.inflation, True) + (f"  {fmt_ci(boot.inflation_ci)}" if boot else ""),
        "chance": fmt(result.chance),
        "basis": interval_text(result),
        "single": fmt_ci(single.inflation_ci) if single else "–",
        "without_oversampling": fmt(result.extra_scores.get("corrected_without_oversampling")),
    }


def share_rows(result: AuditResult) -> list[tuple[str, str, str, str, str]]:
    """One row per leak: Shapley share, its CI, effect when fixed alone, effect of leaving it unfixed."""
    boot = result.interval
    rows = []
    for name, value in sorted(result.shapley.items(), key=lambda item: -abs(item[1])):
        ci = boot.shapley_ci.get(name) if boot else None
        rows.append((label(name), fmt(value, True), fmt_ci(ci),
                     fmt(result.game.alone.get(name), True), fmt(result.game.leave_one_out.get(name), True)))
    return rows


def describe_interaction(value: float, inflation: float, tolerance: float = 0.05) -> str:
    """Plain-language meaning of a pairwise interaction."""
    if value is None or math.isnan(value):
        return "Could not be computed"
    scale = abs(inflation) if inflation and not math.isnan(inflation) else 1.0
    if abs(value) < tolerance * scale:
        return "Roughly independent"
    if value < 0:
        return "Overlap: fixing one partly fixes the other"
    return "Mask each other: effect shows when both are fixed"


def interaction_rows(result: AuditResult) -> list[tuple[str, str, str]]:
    """One row per pair of leaks."""
    rows = []
    for (a, b), value in sorted(result.interactions.items(), key=lambda item: -abs(item[1])):
        rows.append((f"{label(a)} × {label(b)}", fmt(value, True), describe_interaction(value, result.inflation)))
    return rows


def chart_data(result: AuditResult):
    """Names, Shapley values and CI half-widths (lower, upper) for the bar chart."""
    boot = result.interval
    names, values, lower, upper = [], [], [], []
    for name, value in sorted(result.shapley.items(), key=lambda item: item[1]):
        names.append(label(name))
        values.append(value)
        ci = boot.shapley_ci.get(name) if boot else None
        if ci is None or any(math.isnan(v) for v in ci):
            lower.append(0.0)
            upper.append(0.0)
        else:
            lower.append(max(value - ci[0], 0.0))
            upper.append(max(ci[1] - value, 0.0))
    return names, values, lower, upper


def sensitivity_text(sensitivity) -> str:
    """The preprocessing check in a few lines."""
    lines = [
        f"{sensitivity.metric}: leaky preprocessing {fmt(sensitivity.leaky)}, "
        f"correct preprocessing {fmt(sensitivity.correct)}",
        f"Difference {fmt(sensitivity.delta, True)} {fmt_ci(sensitivity.delta_ci)}",
    ]
    if sensitivity.selection_active:
        lines.append(f"Feature selection kept {sensitivity.k_selected} of {sensitivity.n_encoded_features} features.")
    else:
        lines.append("Every feature was kept, so only imputation and scaling differ.")
    lines.append("This is a sensitivity check with LeakDeflator's own model, not a detection of the original pipeline.")
    return "\n".join(lines)
