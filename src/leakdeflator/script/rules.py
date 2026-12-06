"""The leaks that can be read from the events of a script (see `flow.py`)."""
from __future__ import annotations

from dataclasses import dataclass

from .flow import ALL, HELD_OUT, TEST, TRAIN, VAL, Event, Learned

LEAKS = {
    "S1": "preprocessing_before_split",
    "S2": "selection_before_split",
    "S3": "preprocessing_outside_cv",
    "S4": "resampling_before_split",
    "S5": "resampling_test_rows",
    "S6": "statistics_of_all_rows",
    "S7": "target_encoding_all_rows",
    "S8": "refit_on_test",
    "S9": "scored_on_training_rows",
    "S16": "copies_before_split",
}
TITLES = {
    "S1": "Preprocessing fitted before the split",
    "S2": "Feature selection before the split",
    "S3": "Preprocessing fitted outside cross-validation",
    "S4": "Resampling before the split or outside the cross-validation pipeline",
    "S5": "Resampling applied to test rows",
    "S6": "Features built from statistics of all rows",
    "S7": "Target encoding computed with the test rows",
    "S8": "A transformer fitted again on test rows",
    "S9": "Model scored on rows it was trained on",
    "S16": "Rows copied or augmented before the split",
}
BY_KIND = {"preprocess": "S1", "select": "S2", "resample": "S4", "stat": "S6", "target_encode": "S7", "copy": "S16"}
FIXES = {
    "S1": "Split first. Fit the step on the training rows only and apply it to the test rows, or put it in a "
          "Pipeline with the model.",
    "S2": "Split first and select the features on the training rows only, or put the selector in a Pipeline "
          "with the model.",
    "S3": "Put the step in a Pipeline with the model and cross-validate the pipeline, so it is fitted again "
          "inside every fold.",
    "S4": "Split first and resample the training rows only. With cross-validation, put the sampler in an "
          "imbalanced-learn Pipeline.",
    "S5": "Leave the test rows as they are. Resample the training rows only.",
    "S6": "Split first. Compute the statistic on the training rows and use that value for the test rows too.",
    "S7": "Split first. Compute the averages on the training rows only, with out-of-fold values for the "
          "training rows, or use a target encoder inside a Pipeline.",
    "S8": "Fit on the training rows once, then only transform the test rows.",
    "S9": "Score the model on rows it has not seen: fit on the training rows and report the score on the "
          "test rows.",
    "S16": "Split first, then copy or augment rows inside the training part only.",
}
WHAT = {"preprocess": "is fitted", "select": "selects features", "resample": "resamples",
        "stat": "is computed", "target_encode": "averages the target", "copy": "adds rows again"}
ROWS = {ALL: "all rows", TRAIN: "the training rows", TEST: "the test rows", VAL: "the validation rows"}


@dataclass(frozen=True)
class ScriptFinding:
    """One leak read from the code."""

    rule: str       # S1 ... S16
    leak: str       # a stable name, such as "preprocessing_before_split"
    level: str      # "found": the code shows it; "possible": for the user to check
    line: int
    message: str
    fix: str

    @property
    def title(self) -> str:
        return TITLES[self.rule]


def finding(rule: str, line: int, message: str, level: str = "found") -> ScriptFinding:
    return ScriptFinding(rule, LEAKS[rule], level, line, message, FIXES[rule])


def describe(learned: Learned) -> str:
    return f"{learned.name} {WHAT[learned.kind]} on {ROWS.get(learned.source, 'rows')}"


def apply(events: list[Event]) -> list[ScriptFinding]:
    found: dict[tuple, ScriptFinding] = {}
    seen: set[Learned] = set()

    def report(rule: str, line: int, message: str) -> None:
        found.setdefault((rule, line), finding(rule, line, message))

    def from_learned(learned: Learned, rule: str, after: str) -> None:
        if learned in seen:
            return
        seen.add(learned)
        report(rule, learned.line, f"{describe(learned)}, {after}.")

    # 1. something learned from all rows, and then the rows are split
    for event in events:
        if event.kind == "split" and event.detail.get("how") != "folds":
            for learned in sorted(event.value.learned, key=lambda item: item.line):
                if learned.source == ALL and not learned.fold:
                    from_learned(learned, BY_KIND[learned.kind], f"and the split comes after (line {event.line})")

    # 2. something learned from the rows that are then cross-validated: every fold's test part was seen
    for event in events:
        folds = event.kind == "split" and event.detail.get("how") == "folds"
        if not (folds or event.kind == "cv"):
            continue
        for learned in sorted(event.value.learned, key=lambda item: item.line):
            if learned.fold or learned.source not in (ALL, event.value.role):
                continue
            rule = {"resample": "S4", "copy": "S16", "target_encode": "S7"}.get(learned.kind, "S3")
            from_learned(learned, rule, f"before the cross-validation on line {event.line}, so each fold's "
                                        f"test part had already been used")

    # 3. a model is trained on data that carries something learned from test rows
    for event in events:
        if event.kind == "fit" and event.value.role in (TRAIN, ALL):
            for learned in sorted(event.value.learned, key=lambda item: item.line):
                from_test_rows = learned.source in HELD_OUT or (learned.source == ALL and event.value.role == TRAIN)
                if not learned.fold and from_test_rows:
                    from_learned(learned, BY_KIND[learned.kind],
                                 f"and reaches the training data of the model on line {event.line}")

    # 4. test rows resampled, or a transformer fitted on them
    for event in events:
        if event.kind == "held_out_resample":
            report("S5", event.line, f"{event.estimator.name} resamples {ROWS[event.value.role]}. The score is "
                                     f"then measured on rows that are not the real test rows.")
        if event.kind == "held_out_fit" and transformer(event.estimator):
            report("S8", event.line, f"{event.estimator.name} is fitted on {ROWS[event.value.role]}. They must "
                                     f"only be transformed with what the training rows gave.")
        if event.kind == "eval":
            for learned in sorted(event.value.learned, key=lambda item: item.line):
                if learned.source in HELD_OUT and not learned.fold and learned.kind in ("stat", "preprocess", "select"):
                    report("S8", learned.line, f"{describe(learned)}, and those rows are scored on line "
                                               f"{event.line}. Use the value from the training rows.")

    # 5. a model scored on rows it was trained on
    held_out_scores = {id(e.estimator) for e in events
                       if e.kind == "eval" and e.estimator is not None and e.value.role in HELD_OUT and not overlap(e)}
    cross_validated = {id(e.estimator) for e in events if e.kind == "cv" and e.estimator is not None}
    for event in events:
        if event.kind != "eval" or event.estimator is None or event.detail.get("fitted") is None:
            continue
        fitted = event.detail["fitted"]
        line = event.detail["fit_line"]
        if overlap(event):
            report("S9", line, f"The model is trained on all rows (line {line}) and scored on line {event.line} on "
                               f"rows that were among them.")
        elif (fitted.role == TRAIN and event.value.role == TRAIN and not event.value.fold
              and id(event.estimator) not in held_out_scores | cross_validated):
            report("S9", event.line, f"The only score of this model (line {event.line}) is computed on the rows it "
                                     f"was trained on.")
    return sorted(found.values(), key=lambda item: (item.line, item.rule))


def overlap(event: Event) -> bool:
    """The model was fitted on all rows and is scored on some of them."""
    fitted = event.detail.get("fitted")
    return fitted is not None and fitted.role == ALL and event.value.role in (ALL, TRAIN, TEST, VAL)


def transformer(estimator) -> bool:
    return estimator.category in ("transformer", "selector", "target_encoder") or estimator.transforms

