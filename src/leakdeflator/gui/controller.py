"""The parts of the desktop interface that do not need Tkinter, so they can be tested anywhere."""
from __future__ import annotations

import math
import re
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

# The leaks that are counted in features; the others are counted in test rows.
COLUMN_LEAKS = ("target_proxy", "id_leakage", "missingness_proxy", "target_encoding")
# The checks that flag columns for the user's judgement. A flag is something to check, not a leak found: a strong
# honest feature looks the same as a proxy, and only the user can tell them apart.
CHECK_LEAKS = tuple(FLAG_REASONS)

# What the status line says when an answer changed after the checks or the measurement had run.
CHANGED_STATUS = "Your answers changed, so the earlier findings were cleared. Look for leaks again."
OPTIONS_CHANGED_STATUS = "An option of the measurement changed, so the earlier answer was cleared. Measure again."
# What the status line says on each step when nothing else is going on (see `resting_status`).
START_STATUS = "Start with your data file."
ANSWERING_STATUS = "Answer the three questions, then look for leaks."
READY_STATUS = "The three answers are in. Look for leaks when you are ready."
BACK_ON_SET_UP_STATUS = "These answers are what the findings were built from. Changing one clears them."
DONE_STATUS = "Done. Export the report to save the numbers and a script that reproduces them."
FORM_ERROR_STATUS = "One answer needs a look: see the note in red."

# The side panel of the first step, when no column says which rows belong together.
NO_GROUP_NOTE = ("No column says which rows belong together. That is fine when every row is a different person "
                 "or item.")
# Under the button of the preprocessing check: what it does, and why it may be off.
SENSITIVITY_HINT = "Would preparing the data before the split have changed the score?"
SENSITIVITY_OFF_HINT = ("Needs LeakDeflator's own model, so it is not offered when predictions are scored.")

# How the warnings that change what the numbers mean begin, as core/audit.py writes them: too few test rows or
# groups to trust the interval, and a fixed model that does no better than one with no skill. They are shown
# right under the numbers; the other warnings stay at the foot of the page.
KEY_WARNING_STARTS = ("Only ", "Over 1% of bootstrap samples", "Some combinations of fixes left too few",
                      "The fixes remove every test row", "After the fixes, the model")

# The window's first size and its smallest one, in pixels, and the room left on the screen for its frame and the
# task bar or dock.
WINDOW_SIZE, SMALLEST_SIZE, SCREEN_MARGIN = (1180, 800), (980, 680), (40, 100)
# How a detector's message starts when the check could not be run.
NOT_RUN = ("Skipped:", "Not checked:", "Cannot assess")
METRIC_NAMES = {"r2": "R²", "roc_auc": "ROC AUC", "accuracy": "accuracy", "balanced_accuracy": "balanced accuracy",
                "f1": "F1", "mae": "MAE", "rmse": "RMSE"}

METRIC_CHOICES = ["auto", *METRICS]
REPORTED_METRIC_CHOICES = list(METRICS)
MODEL_CHOICES = ["boosting", "linear"]
CI_METHOD_CHOICES = ["bca", "percentile"]
# What the drop-downs show for each choice; the form keeps the code underneath.
CHOICE_LABELS = {
    "metric": {"auto": "Automatic (default)", "roc_auc": "ROC AUC", "accuracy": "Accuracy",
               "balanced_accuracy": "Balanced accuracy", "f1": "F1", "r2": "R²",
               "mae": "MAE (mean absolute error)", "rmse": "RMSE (root mean squared error)"},
    "model": {"boosting": "Gradient boosting (default)", "linear": "Linear model"},
    "ci_method": {"bca": "BCa (default)", "percentile": "Percentile"},
}


def choice_label(kind: str, code: str) -> str:
    """The words a drop-down shows for a code ("" stays "")."""
    if not code:
        return ""
    return CHOICE_LABELS.get(kind, {}).get(code, metric_name(code) if kind == "metric" else code)


def choice_code(kind: str, words: str) -> str:
    """The code behind the words a drop-down shows."""
    for code, label in CHOICE_LABELS.get(kind, {}).items():
        if label == words:
            return code
    return words


def label(leak_type: str) -> str:
    """A readable name for a leakage type."""
    return LEAK_LABELS.get(leak_type, leak_type.replace("_", " ").capitalize())


def metric_name(metric: str) -> str:
    """A metric as it is written in a sentence."""
    return METRIC_NAMES.get(metric, metric)


def join_names(names) -> str:
    """Names as a phrase: "Group leakage, target proxies and near-duplicates"."""
    names = list(names)
    later = [name if name.split()[0].isupper() else name[0].lower() + name[1:] for name in names[1:]]
    names = names[:1] + later
    if len(names) < 2:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


def initial_size(screen_width: int, screen_height: int, scale: float = 1.0) -> tuple[int, int, int, int]:
    """The window's first width and height and its smallest ones, kept inside the screen.

    On a 1366x768 laptop the usual 800 pixels would push the step's main button under the task bar. `scale`
    enlarges the sizes on high-resolution screens (see `theme.ui_scale`); the screen still caps them.
    """
    width = min(round(WINDOW_SIZE[0] * scale), screen_width - SCREEN_MARGIN[0])
    height = min(round(WINDOW_SIZE[1] * scale), screen_height - SCREEN_MARGIN[1])
    return (width, height, min(round(SMALLEST_SIZE[0] * scale), width),
            min(round(SMALLEST_SIZE[1] * scale), height))


def still_needed(loaded: bool, split: bool, target: bool) -> str:
    """What the first step still lacks, as one sentence for its side panel."""
    missing = [words for done, words in ((loaded, "your data file"), (split, "how it was split"),
                                         (target, "the column the model predicts")) if not done]
    if not missing:
        return "All three answers are in. Look for leaks when you are ready."
    listed = missing[0] if len(missing) == 1 else ", ".join(missing[:-1]) + " and " + missing[-1]
    return f"Still needed: {listed}."


def checks_done_status(flagged: bool, stand_in: bool) -> str:
    """The status line of the second step once the checks have run."""
    if flagged and stand_in:
        return ("The checks are done. Tick the flagged features to check with a stand-in model, then measure the "
                "inflation.")
    if flagged:
        return "The checks are done. Tick the flagged features to leave out, then measure the inflation."
    return "The checks are done. Measure the inflation when you are ready."


def resting_status(step: str, loaded: bool, checked: bool, flagged: bool = False, stand_in: bool = False,
                   ready: bool = False) -> str:
    """What the status line says when a step is opened: what that step is waiting for, not the last message
    of another step."""
    if step == "inputs":
        if checked:
            return BACK_ON_SET_UP_STATUS
        return READY_STATUS if ready else ANSWERING_STATUS if loaded else START_STATUS
    if step == "findings":
        return checks_done_status(flagged, stand_in)
    return DONE_STATUS


def sensitivity_hint(result) -> str:
    """The line under the preprocessing button: what it does, or why it cannot be pressed."""
    if result is not None and result.mode != "retrain":
        return SENSITIVITY_OFF_HINT
    return SENSITIVITY_HINT


def open_folder(path) -> bool:
    """Show a folder in the computer's file manager. False when that could not be started."""
    import os
    import subprocess
    import sys

    try:
        if sys.platform == "win32":
            os.startfile(str(path))                                  # noqa: S606  (the user's own folder)
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        return False
    return True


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
        problem = self.problem()
        if problem is not None:
            raise InputError(problem[1])

    def problem(self) -> tuple[str, str] | None:
        """What is wrong with the form, as (where, message), or None.

        "where" is the part of the form the message belongs under, so the window can write it there instead of
        in a pop-up: "data", "split", "target", "predictions", "review", or "options" for the advanced ones.
        """
        if not self.data_path:
            return "data", "Choose a data file."
        if not Path(self.data_path).exists():
            return "data", f"Data file not found: {self.data_path}"
        if not self.target:
            return "target", "Choose the target column."
        if bool(self.split_column) == bool(self.split_file):
            return "split", "Give the split either as a column of the data file or as a separate split file."
        if self.split_file and not Path(self.split_file).exists():
            return "split", f"Split file not found: {self.split_file}"
        if self.predictions_path and not Path(self.predictions_path).exists():
            return "predictions", f"Predictions file not found: {self.predictions_path}"
        roles = {"target": self.target, "split": self.split_column, "group": self.group_col,
                 "time": self.time_col, "ID": self.id_col, "batch": self.batch_col}
        used = {}
        for role, column in roles.items():
            if column is None:
                continue
            if column in used:
                advanced = {"time", "ID", "batch"}
                where = "options" if {used[column], role} <= advanced else "target"
                return where, f"The column '{column}' is chosen as both the {used[column]} and the {role} column."
            used[column] = role
        if self.n_boot < 0 or self.n_repeats < 0:
            return "options", "The numbers of bootstrap samples and seed repeats cannot be negative."
        if self.metric not in METRIC_CHOICES:
            return "options", f"Unknown metric '{self.metric}'."
        if self.model not in MODEL_CHOICES:
            return "options", f"Unknown model '{self.model}'."
        if self.ci_method not in CI_METHOD_CHOICES:
            return "options", f"Unknown interval method '{self.ci_method}': choose bca or percentile."
        if self.date_format is not None and "%" not in self.date_format:
            return "options", (f"Write the date format with codes such as %d/%m/%Y (day/month/year), "
                               f"not '{self.date_format}'.")
        if self.review:
            if not (self.reported_text or "").strip():
                return "review", "Enter the reported score as the paper writes it, such as 0.97 or 97%."
            if self.reported_metric not in REPORTED_METRIC_CHOICES:
                return "review", "Choose the metric of the reported score."
            try:
                ReviewInfo.parse(self.reported_text, self.reported_metric)  # a plain message when not a number
            except InputError as exc:
                return "review", str(exc)
            if self.metric not in ("auto", self.reported_metric):
                return "options", (f"A review is scored with the reported metric ({self.reported_metric}); "
                                   f"set the metric option to auto.")
        return None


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


PLAIN_ESTIMANDS = {
    "own_work": "Scored with LeakDeflator's own model, retrained after each fix.",
    "reviewer_filter": "Their own predictions, scored only on the test rows that survive the fixes; nothing is "
                       "retrained.",
    "reviewer_surrogate": "A stand-in model trained on their split, then on the fixed one; it is not their model.",
}
RANGES_SENTENCE = "The small ranges show how far each number could move by chance."


def estimand_text(result: AuditResult) -> str:
    """What the three numbers describe, in one plain sentence under them."""
    return f"{PLAIN_ESTIMANDS[result.estimand]} {RANGES_SENTENCE}"


def estimand_detail(result: AuditResult) -> str:
    """The same in the paper's terms, for the folded details."""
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


@dataclass(frozen=True)
class FindingCard:
    """One leak that was found, as the findings page shows it."""

    leak: str        # "group_leakage"
    name: str        # "Group leakage"
    tag: str         # "Found", or "Reported" for a finding that is not fixed
    sentence: str
    count: str       # "1,199", or "" when there is nothing to count
    unit: str        # "test rows"


def _count(finding) -> tuple[str, str]:
    n = finding.n_affected
    if not n:
        return "", ""
    if finding.leak_type in COLUMN_LEAKS:
        unit = "feature"
    elif finding.leak_type == "batch_confounding":
        unit = "value only in test"
    else:
        unit = "test row"
    if n != 1:
        unit = unit.replace("value", "values") if unit.startswith("value") else unit + "s"
    return f"{n:,}", unit


def _in_fix_order(findings) -> list:
    return sorted(findings, key=lambda f: ORDER.index(f.leak_type) if f.leak_type in ORDER else len(ORDER))


# A verb after "1 feature(s)" and the like, and its form for one.
ONE_FORMS = {"predict": "predicts", "hold": "holds", "appear": "appears"}
# Advice at the end of a check's sentence that the "Your call" box under it already gives.
REPEATED_ADVICE = (" Check whether each one is available at prediction time before dropping it.",)
_COUNTED = re.compile(r"\b(\d+) ((?:\w+ )?\w+)\(s\)(,?) (\w+)")
# A count of 1,000 or more: a whole number followed by what is counted, so a year or a seed is not touched.
_BIG_COUNT = re.compile(r"(?<![\w.,/:-])(\d{4,})(?= (?:test |training |train |of the )?"
                        r"(?:rows?|groups?|features?|columns?|values?|cells?|samples?|copies|pairs?)\b)")


def tidy(message: str, said_below: bool = False) -> str:
    """A check's sentence as the window shows it.

    The core writes "1 feature(s) predict" and "1199 test rows"; on screen that reads "1 feature predicts" and
    "1,199 test rows", like the number beside it. Names in quotes, dates and decimals are left as they are.
    With `said_below`, advice that the "Your call" box repeats is left out. The core's message itself, the JSON
    report and the command line keep their wording.
    """
    if said_below:
        for advice in REPEATED_ADVICE:
            message = message.replace(advice, "")

    def counted(match) -> str:
        count, noun, comma, verb = match.groups()
        if count != "1":
            return f"{count} {noun}s{comma} {verb}"
        return f"{count} {noun}{comma} {verb if comma else ONE_FORMS.get(verb, verb)}"

    parts = re.split(r"('[^']*')", message)          # the odd parts are names in quotes
    one = False
    for position in range(0, len(parts), 2):
        one = one or bool(re.search(r"\b1 (?:\w+ )?\w+\(s\) ", parts[position]))
        text = _COUNTED.sub(counted, parts[position])
        parts[position] = _BIG_COUNT.sub(lambda m: f"{int(m.group(1)):,}", text)
    if one:
        parts[0] = parts[0].replace("on their own", "on its own")
    return "".join(parts)


def finding_cards(findings) -> list[FindingCard]:
    """A card per finding that was detected, in the order the fixes are applied."""
    cards = []
    for finding in _in_fix_order(f for f in findings if f.detected):
        if finding.leak_type == "batch_confounding":
            tag = "Reported"
        else:
            tag = "Check" if finding.leak_type in CHECK_LEAKS else "Found"
        sentence = tidy(finding.message, said_below=finding.leak_type in CHECK_LEAKS)
        cards.append(FindingCard(finding.leak_type, label(finding.leak_type), tag, sentence, *_count(finding)))
    return cards


def clean_checks(findings) -> list[tuple[str, str]]:
    """The checks that ran and found nothing: name and what the check said."""
    return [(label(f.leak_type), tidy(f.message)) for f in findings
            if not f.detected and not f.message.startswith(NOT_RUN)]


def skipped_checks(findings) -> list[tuple[str, str]]:
    """The checks that could not be run, each with its reason."""
    return [(label(f.leak_type), tidy(f.message)) for f in findings
            if not f.detected and f.message.startswith(NOT_RUN)]


def leak_count(findings) -> int:
    """How many leaks were found. Batch confounding is reported, not fixed, and a column flagged for the user's
    judgement is something to check (see `check_count`), so neither is counted."""
    return sum(1 for f in findings if f.detected and f.leak_type != "batch_confounding"
               and f.leak_type not in CHECK_LEAKS)


def check_count(findings) -> int:
    """How many columns wait for the user's judgement."""
    return sum(f.n_affected or 1 for f in findings if f.detected and f.leak_type in CHECK_LEAKS)


def findings_title(findings, in_script: int = 0) -> tuple[str, str]:
    """The title of the findings page and the line under it. `in_script` is how many findings the script has.

    Leaks found and columns to check are counted apart, so strong honest features are never announced as a leak.
    """
    count, checks = leak_count(findings), check_count(findings)
    to_check = f"{checks} column{'' if checks == 1 else 's'} to check"
    if count == 0 and checks:
        head = "We found no leak in the data" if in_script else "We found no leak"
        return f"{head}, and {to_check}", ("The rows and the split look clean. Some columns predict the target "
                                           "very well: decide below whether each is fair to use.")
    if count == 0 and in_script:
        return "We found no leak in the data", ("The checks found nothing in the data and its split. What was read "
                                                "in your script is below.")
    if count == 0:
        return "We found no leak", ("The checks found nothing in the data and its split. You can still measure "
                                    "the score to have it on record.")
    if checks:
        leaks = "1 leak" if count == 1 else f"{count} leaks"
        return f"We found {leaks} and {to_check}", ("Nothing has been measured yet. Look at them below, and decide "
                                                    "about the flagged columns before you measure.")
    if count == 1:
        return "We found 1 leak", "Nothing has been measured yet. Look at it below, then see what it did to the score."
    return (f"We found {count} leaks", "Nothing has been measured yet. Look at them below, then see what they "
                                       "did to the score.")


def next_step(audit: Audit, ticked) -> tuple[str, str, str]:
    """What measuring will do with the columns ticked so far: a heading, the leaks by name, and a few words."""
    fixes = planned_fixes(audit, ticked)
    count = len(fixes)
    if count == 0:
        head, text = "Nothing to fix", "Measuring will report the score as it is, with no inflation."
    elif count == 1:
        head = "1 leak to fix"
        text = ("LeakDeflator works out the score with the leak fixed and without: 2 combinations. The difference "
                "is what the leak did to the score.")
    else:
        head = f"{count} leaks to fix"
        text = (f"LeakDeflator works out the score with each leak fixed, alone and together: {2 ** count} "
                "combinations. That is how it tells how much each leak accounts for.")
    owner = audit.flagged_columns()
    waiting = [column for column in owner if column not in set(ticked)]
    if ticked and audit.estimand == "reviewer_filter":
        text += " The ticked features are checked separately with a stand-in model, outside the shares."
    elif waiting:
        leaks = join_names(label(leak) for leak in dict.fromkeys(owner[column] for column in waiting))
        leaks = leaks if leaks.split()[0].isupper() else leaks[0].lower() + leaks[1:]
        text += f" Waiting for your call: {leaks}. Tick a column on the left to count it in."
    return head, join_names(label(name) for name in fixes), text


# What the user is asked about the columns a leak flagged: the matter, then what a tick does. Each is worded
# for one column and for several.
CALLS = {
    "target_proxy": (("Leave this column out only if it would not be known when the model is used.",
                      "Leave a column out only if it would not be known when the model is used."),
                     ("Tick it to leave it out.", "Tick the ones to leave out.")),
    "id_leakage": (("A record number should say nothing about the target, but this one predicts it.",
                    "A record number should say nothing about the target, but these predict it."),
                   ("Tick it to leave it out.", "Tick the ones to leave out.")),
    "missingness_proxy": (("The empty cells of this column give the target away.",
                           "The empty cells of these columns give the target away."),
                          ("Keep it if the cells would be empty for the same reason when the model is used; if "
                           "not, tick it to leave it out.",
                           "Keep a column if its cells would be empty for the same reason when the model is "
                           "used; if not, tick it to leave it out.")),
}
STAND_IN_CALL = ("Their predictions cannot show what leaving a column out does, so a ticked column is checked "
                 "with a stand-in model instead.")


def call_text(leak: str, count: int, stand_in: bool = False) -> str:
    """The words under "Your call" for the columns one leak flagged.

    In a review that scores the authors' predictions nothing is retrained, so a tick cannot leave a column
    out; `stand_in` words the tick as what it does there.
    """
    matter, action = CALLS.get(leak, CALLS["target_proxy"])
    several = 0 if count == 1 else 1
    return f"{matter[several]} {STAND_IN_CALL if stand_in else action[several]}"


def script_lines(audit: Audit) -> list[tuple[str, str, str, str]]:
    """The script's findings for a panel of their own: title, "Found" or "Possible", where, message."""
    words = {"Yes": "Found", "Possible": "Possible"}
    return [(title.removeprefix("Script: "), words[status], where, message)
            for title, status, where, message in script_rows(audit) if status in words]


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


@dataclass(frozen=True)
class ScoreTile:
    """One of the three numbers at the top of the answer."""

    kind: str        # "leaky", "corrected" or "inflation"
    label: str
    value: str
    interval: str    # "0.993 to 0.997", or "" without a bootstrap


@dataclass(frozen=True)
class ShareBar:
    """What one leak accounts for, as a bar."""

    name: str
    share: str       # "+0.945"
    interval: str    # "+0.341 to +4.085", or ""
    part: float      # the length of the bar, as a part of all the leaks together
    kind: str        # "main" for the largest, "other", or "lowers" for a share below zero
    note: str
    diverging: bool = False   # drawn from a centre line, `part` signed, when some share is below zero


def _span(ci, signed: bool = False) -> str:
    if ci is None or any(v is None or math.isnan(v) for v in ci):
        return ""
    return f"{fmt(ci[0], signed)} to {fmt(ci[1], signed)}"


def _inflated(result: AuditResult) -> bool:
    value = result.inflation
    return bool(result.shapley) and not math.isnan(value) and round(value, 3) > 0


# A fixed model that beats the no-skill score by less than this does no better than guessing (the same margin as
# the "barely better than a model with no skill" warning of core/audit.py).
NO_SKILL_MARGIN = 0.02


def no_better_than_chance(result: AuditResult) -> bool:
    """Whether the fixed score is no better than a model with no skill."""
    chance, corrected = result.chance, result.corrected
    if chance is None or corrected is None or math.isnan(chance) or math.isnan(corrected):
        return False
    return METRICS[result.metric].gain(corrected, chance) < NO_SKILL_MARGIN


def answer_title(result: AuditResult) -> tuple[str, str]:
    """The answer in one line. The second part is the number, which the page shows in its own colour.

    When leakage inflated the score, the title leads with the score once the leaks are fixed: that is the number
    a reader will quote. How much the leaks added goes in the line under it, because a difference on its own
    (+1.781 on an R² scale) is easy to misread.
    """
    if not result.shapley:
        return "Nothing in the data needed fixing", ""
    if math.isnan(result.inflation):
        return "The inflation could not be measured", ""
    if _inflated(result):
        if no_better_than_chance(result):
            return "With the leaks fixed, the model is no better than guessing: ", fmt(result.corrected)
        if METRICS[result.metric].greater_is_better:
            return "With the leaks fixed, the score drops to ", fmt(result.corrected)
        return "With the leaks fixed, the error rises to ", fmt(result.corrected)
    return "The leaks did not inflate the score", ""


def answer_lead(result: AuditResult) -> str:
    """The line under the title: the score before and after, or, when the leaks inflated it, the score before
    and how much better the leaks made it look."""
    metric, leaky, corrected = metric_name(result.metric), fmt(result.leaky), fmt(result.corrected)
    if result.estimand == "reviewer_surrogate":
        who, scores, later = "A stand-in model trained on their split", "scores", "it scores"
    elif result.mode == "predictions":
        who = "Their predictions" if result.review is not None else "Your predictions"
        scores, later = "score", "they score"
    else:
        who, scores, later = "The model", "scores", "it scores"
    if not result.shapley:
        return f"{who} {scores} {metric} {leaky}, and there was no leak in the data to fix."
    if _inflated(result):
        rows = " The fixed score uses the test rows that survive the fixes." if result.mode == "predictions" else ""
        return (f"{who} looked like {metric} {leaky}.{rows} The leaks made the score look "
                f"{fmt(abs(result.inflation))} better than it is.")
    after = "On the test rows that survive the fixes" if result.mode == "predictions" else "With the leaks fixed"
    return f"{who} looked like {metric} {leaky}. {after} {later} {corrected}."


def key_warnings(warnings) -> tuple[list[str], list[str]]:
    """Split the result's warnings: those that change what the numbers mean, shown right under them, and the
    rest, shown at the foot of the page."""
    key = [w for w in warnings if w.startswith(KEY_WARNING_STARTS)]
    return key, [w for w in warnings if w not in key]


def score_tiles(result: AuditResult) -> list[ScoreTile]:
    """The score with the leaks, the score without them, and the difference."""
    boot = result.interval
    fixed = "With the leaks fixed"
    return [
        ScoreTile("leaky", "Looked like", fmt(result.leaky), _span(boot.leaky_ci) if boot else ""),
        ScoreTile("corrected", fixed, fmt(result.corrected), _span(boot.corrected_ci) if boot else ""),
        ScoreTile("inflation", "Difference", fmt(result.inflation, True),
                  _span(boot.inflation_ci, True) if boot else ""),
    ]


def result_facts(result: AuditResult) -> list[tuple[str, str]]:
    """The small print under the three numbers; a line that does not apply is left out."""
    head = headline(result)
    facts = [("Metric", metric_name(result.metric)),
             ("Reported (paper)", head["reported"]),
             ("Reproduced from the predictions file", head["reproduced"]),
             ("Intervals", head["basis"] if result.interval is not None else "–"),
             ("This split only", _span(result.bootstrap.inflation_ci, True) if result.pooled is not None else "–"),
             ("No-skill score", head["chance"]),
             ("Corrected, without oversampling", head["without_oversampling"])]
    return [(name, value) for name, value in facts if value not in ("–", "")]


def share_bars(result: AuditResult) -> list[ShareBar]:
    """One bar per leak, largest first. The lengths add up to one."""
    boot = result.interval
    values = [value for value in result.shapley.values() if not math.isnan(value)]
    total = sum(abs(value) for value in values)
    largest = max((abs(value) for value in values), default=0.0)
    diverging = any(value < 0 for value in values)
    bars = []
    for position, (name, value) in enumerate(sorted(result.shapley.items(), key=lambda item: -abs(item[1]))):
        missing = math.isnan(value)
        if diverging:                   # from a centre line, against the largest share, keeping the sign
            part = 0.0 if missing or not largest else value / largest
        else:
            part = 0.0 if missing or not total else abs(value) / total
        kind = "lowers" if not missing and value < 0 else ("main" if position == 0 else "other")
        if len(result.shapley) == 1:             # alone and last are the same thing, and both are the share
            note = "The only leak that was fixed, so the whole difference is its own."
        else:
            note = (f"Fixed on its own: {fmt(result.game.alone.get(name), True)}. Added when the others are "
                    f"already fixed: {fmt(result.game.leave_one_out.get(name), True)}.")
        bars.append(ShareBar(label(name), fmt(value, True), _span(boot.shapley_ci.get(name), True) if boot else "",
                             part, kind, note, diverging))
    return bars


# An interaction this large, against the whole inflation, changes how the bars read and gets a sentence.
STRONG_INTERACTION = 0.5


def _lower_first(name: str) -> str:
    return name if name.split()[0].isupper() else name[0].lower() + name[1:]


def combination_sentence(result: AuditResult) -> str:
    """One sentence when two leaks mask each other or overlap strongly, or ""."""
    if not result.interactions or result.inflation is None or math.isnan(result.inflation):
        return ""
    (a, b), value = max(result.interactions.items(), key=lambda item: abs(item[1]))
    if math.isnan(value) or abs(value) < STRONG_INTERACTION * abs(result.inflation) or not result.inflation:
        return ""
    if value > 0:
        return (f"Fixing {_lower_first(label(a))} or {_lower_first(label(b))} alone barely changes the score; "
                "the inflation shows when both are fixed.")
    return (f"{label(a)} and {_lower_first(label(b))} overlap: fixing either one already removes most of what "
            "both did.")


def interaction_lines(result: AuditResult) -> list[str]:
    """How each pair of leaks combines, one sentence per pair."""
    return [f"{pair}: {value}. {meaning}." for pair, value, meaning in interaction_rows(result)]


def sensitivity_text(sensitivity) -> str:
    """The preprocessing check in a few lines."""
    lines = [
        f"{metric_name(sensitivity.metric)}: leaky preprocessing {fmt(sensitivity.leaky)}, "
        f"correct preprocessing {fmt(sensitivity.correct)}",
        f"Difference {fmt(sensitivity.delta, True)} {fmt_ci(sensitivity.delta_ci)}",
    ]
    if sensitivity.selection_active:
        lines.append(f"Feature selection kept {sensitivity.k_selected} of {sensitivity.n_encoded_features} features.")
    else:
        lines.append("Every feature was kept, so only imputation and scaling differ.")
    lines.append("This is a sensitivity check with LeakDeflator's own model, not a detection of the original pipeline.")
    return "\n".join(lines)


def export_name(audit: Audit) -> str:
    """The file name the save dialog suggests: "LeakDeflator report parkinsons_updrs 2026-12-10.zip"."""
    from datetime import date

    data = audit.sources.get("data") if audit is not None else None
    stem = Path(data).stem if isinstance(data, str) else ""
    stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in stem)[:40]
    return " ".join(part for part in ("LeakDeflator report", stem, date.today().isoformat()) if part) + ".zip"


def plain_summary(result: AuditResult, extra: str = "") -> str:
    """The result as plain text, for the clipboard and the page.

    It opens with the page's own title and line. Under them comes the core's summary, line for line, with the
    names used on the page ("Group leakage", "R²") in place of the codes (`group_leakage`, `r2`). `extra` is
    added at the end (the stand-in check, the preprocessing check).
    """
    words, number = answer_title(result)
    codes = sorted(set(result.shapley) | set(LEAK_LABELS), key=len, reverse=True)
    lines = []
    for position, line in enumerate(result.summary().splitlines()):
        if position == 0 and line.startswith(f"{result.metric}:"):
            line = metric_name(result.metric) + line[len(result.metric):]
        line = line.replace(f"({result.metric}).", f"({metric_name(result.metric)}).")
        share = re.fullmatch(r"  (\w+)\s+(\S+)", line)
        if share and share.group(1) in codes:                    # a leak's share: its name, the number in line
            line = f"  {label(share.group(1)):<24} {share.group(2)}"
        else:
            for code in codes:
                line = re.sub(rf"\b{re.escape(code)}\b", _lower_first(label(code)), line)
        lines.append(line)
    text = "\n".join([(words + number).strip(), answer_lead(result), "", *lines])
    return text + ("\n\n" + extra if extra else "")


# Under the export button: what an export holds and, once one is saved, where it went.
EXPORT_NOTE = ("Saves one zip file. Inside, report.html explains the result; the cleaned data and a script that "
               "reproduces the audit are in its files folder.")


def exported_note(paths) -> str:
    """The line under the export button once a report is saved."""
    first = Path(paths[0])
    if first.suffix == ".zip":
        return f"Saved {first.name}. Unzip it and open report.html first."
    return "Saved. Open report.html first."


def exported_message(paths) -> tuple[str, str]:
    """The title and text of the message shown once the report is written."""
    first = Path(paths[0])
    if first.suffix == ".zip":
        return ("Report saved", f"Saved {first.name} in {first.parent}.\n\nUnzip it and open report.html first: it "
                "explains the result in plain words. The other files are in the files folder, and the report "
                "says what each one is for.")
    return ("Report saved", f"Saved in {first.parent}.\n\nOpen report.html first: it explains the result in "
            "plain words and says what each of the other files is for.")
