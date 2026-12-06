"""The leaks that can be read from the events of a script (see `flow.py`)."""
from __future__ import annotations

from dataclasses import dataclass

from .flow import ALL, HELD_OUT, ID_WORDS, TEST, TRAIN, VAL, Event, Flow, Learned, looks_like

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
    "S10": "no_test_set",
    "S11": "test_set_used_to_choose",
    "S12": "split_ignores_groups",
    "S13": "split_ignores_time",
    "S14": "target_among_features",
    "S15": "id_among_features",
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
    "S10": "No separate test set",
    "S11": "Test set used to choose",
    "S12": "Random split although the rows belong to groups",
    "S13": "Shuffled split on time-ordered data",
    "S14": "The target among the features",
    "S15": "An ID column kept as a feature",
    "S16": "Rows copied or augmented before the split",
}
# steps that learn only which categories exist: fitting them on all rows rarely moves a score
NAMES_ONLY = {"LabelEncoder", "OrdinalEncoder", "OneHotEncoder", "LabelBinarizer", "MultiLabelBinarizer"}
NAMES_ONLY_NOTE = (" It learns only the names of the categories, so the score is rarely affected; a category "
                   "that occurs only in the test rows is the exception.")
MEASURED = ("S1", "S2", "S3")     # the leaks an audit can run both ways (core/sensitivity.py)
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
    "S10": "Keep some rows aside before choosing anything, and report the score of the chosen model on those "
           "rows once.",
    "S11": "Choose on a validation part cut from the training rows, or by cross-validation on the training "
           "rows. Score the test rows once, at the end.",
    "S12": "Split by group, so that all rows of a group are on one side: GroupShuffleSplit, GroupKFold, or "
           "the groups argument of cross-validation.",
    "S13": "Split by time: train on the earlier rows and test on the later ones (a date cut, "
           "train_test_split(shuffle=False) or TimeSeriesSplit).",
    "S14": "Take the column out of the features. A model must not be given the answer.",
    "S15": "Take the column out of the features unless it carries real information at prediction time.",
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
    column: str | None = None     # the column the finding is about, when there is one
    step: str | None = None       # S1 to S3: the step that was fitted too early, such as "StandardScaler"

    @property
    def title(self) -> str:
        return TITLES[self.rule]


def finding(rule: str, line: int, message: str, level: str = "found", column: str | None = None,
            step: str | None = None) -> ScriptFinding:
    return ScriptFinding(rule, LEAKS[rule], level, line, message, FIXES[rule], column, step)


def describe(learned: Learned) -> str:
    return f"{learned.name} {WHAT[learned.kind]} on {ROWS.get(learned.source, 'rows')}"


def apply(flow: Flow) -> list[ScriptFinding]:
    """Every leak the events of a script show, in the order of the lines."""
    events = flow.events
    found: dict[tuple, ScriptFinding] = {}
    seen: set[Learned] = set()

    def report(rule: str, line: int, message: str, level: str = "found", column: str | None = None,
               step: str | None = None) -> None:
        found.setdefault((rule, line, column), finding(rule, line, message, level, column, step))

    def from_learned(learned: Learned, rule: str, after: str) -> None:
        if learned in seen:
            return
        seen.add(learned)
        names_only = learned.kind == "preprocess" and learned.name in NAMES_ONLY
        report(rule, learned.line, f"{describe(learned)}, {after}." + (NAMES_ONLY_NOTE if names_only else ""),
               "possible" if names_only else "found", step=learned.name if rule in MEASURED else None)

    def learned_in(event: Event) -> list[Learned]:
        return sorted((item for item in event.value.learned if item.kind in BY_KIND), key=lambda item: item.line)

    # 1. something learned from all rows, and then the rows are split
    for event in events:
        if event.kind == "split" and event.detail.get("how") != "folds":
            for learned in learned_in(event):
                if learned.source == ALL and not learned.fold:
                    from_learned(learned, BY_KIND[learned.kind], f"and the split comes after (line {event.line})")

    # 1b. something learned from the training rows, and those rows are then split again. If no other held-out
    #     part is ever scored, the part held out by this second split is the test set, and it had been seen.
    #     (A table that is only named "train", or the labelled part of a competition file, is the usual case.)
    for event in events:
        again = event.kind == "split" and event.detail.get("how") != "folds" and event.value.role == TRAIN
        if not again or event.value.fold:
            continue
        scored_elsewhere = any(e.kind == "eval" and e.value.role in HELD_OUT and not e.value.fold
                               and e.value.cut != event.line for e in events)
        if scored_elsewhere:
            continue
        for learned in learned_in(event):
            if learned.source == TRAIN and not learned.fold and learned.line < event.line:
                from_learned(learned, BY_KIND[learned.kind], f"and those rows are split again on line {event.line}, "
                                                             f"so the part held out there had already been seen")

    # 2. something learned from the rows that are then cross-validated: every fold's test part was seen
    for event in events:
        folds = event.kind == "split" and event.detail.get("how") == "folds"
        if not (folds or event.kind == "cv"):
            continue
        for learned in learned_in(event):
            if learned.fold or learned.source not in (ALL, event.value.role):
                continue
            rule = {"resample": "S4", "copy": "S16", "target_encode": "S7"}.get(learned.kind, "S3")
            from_learned(learned, rule, f"before the cross-validation on line {event.line}, so each fold's "
                                        f"test part had already been used")

    # 2b. the folds are drawn over other data (the labels, row numbers), and the rows of a fold are then taken
    #     from a table that carries something learned before the loop
    for event in events:
        if event.kind != "eval" or not event.value.fold or event.value.role not in HELD_OUT:
            continue
        for learned in learned_in(event):
            if learned.fold or learned.source not in (ALL, TRAIN):
                continue
            rule = {"resample": "S4", "copy": "S16", "target_encode": "S7"}.get(learned.kind, "S3")
            from_learned(learned, rule, f"before the folds, so the test part of each fold (scored on line "
                                        f"{event.line}) had already been used")

    # 3. a model is trained on data that carries something learned from test rows
    for event in events:
        if event.kind == "fit" and event.value.role in (TRAIN, ALL):
            for learned in learned_in(event):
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
            for learned in learned_in(event):
                if learned.source in HELD_OUT and not learned.fold and learned.kind in ("stat", "preprocess", "select"):
                    report("S8", learned.line, f"{describe(learned)}, and those rows are scored on line "
                                               f"{event.line}. Use the value from the training rows.")

    # 5. a model scored on rows it was trained on
    held_out = [e for e in events if e.kind == "eval" and e.value.role in HELD_OUT and not e.value.fold]
    held_out_scores = {id(e.estimator) for e in held_out if e.estimator is not None and not overlap(e)}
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

    no_test_set(flow, held_out, report)
    chosen_on_test(flow, held_out, report)
    groups_and_time(flow, report)
    columns_that_give_the_answer(flow, report)
    return sorted(found.values(), key=lambda item: (item.line, item.rule))


def no_test_set(flow: Flow, held_out: list[Event], report) -> None:
    """S10: models are compared by cross-validation and the winning score is the result."""
    fold_scores = any(e.kind == "eval" and e.value.fold for e in flow.events)
    if held_out or fold_scores:
        return
    for event in flow.events:
        if event.kind == "best_score":
            report("S10", event.line, "The best cross-validation score of the search is reported. It is the highest "
                                      "of many tries, so it is too high, and no other rows are scored.")
    compared = [e for e in flow.events if e.kind == "cv" and not e.detail.get("search")]
    several = any(e.loops for e in compared) or len({id(e.estimator) for e in compared}) > 1
    if several and not any(e.kind == "best_score" for e in flow.events):
        level = "found" if flow.chooses else "possible"
        report("S10", compared[0].line, "Several models are compared by cross-validation and the best score is "
                                        "taken as the result. No rows are kept aside to score the chosen model.", level)


def chosen_on_test(flow: Flow, held_out: list[Event], report) -> None:
    """S11: the test rows help to pick a model, a setting, a threshold or the stopping point."""
    fits_in_loops = {loop for e in flow.events if e.kind == "fit" for loop in e.loops}
    on_test = [e for e in held_out if e.value.role == TEST]
    for event in on_test:
        if event.loops and (event.detail.get("varies") or fits_in_loops & set(event.loops)):
            report("S11", event.line, "The test rows are scored inside a loop over candidates, so they help to "
                                      "choose. The score reported afterwards is no longer an honest test.")
    for event in flow.events:
        if event.kind == "fit" and any(v.data() and v.role == TEST for v in event.detail.get("eval_set", [])):
            report("S11", event.line, "The test rows are given to the model as eval_set, so they decide when "
                                      "training stops.")
        watched = event.kind == "fit" and any(v.data() and v.role == TEST and not v.fold
                                              for v in event.detail.get("validation_data", []))
        if watched:
            report("S11", event.line, "The test rows are given to the model as validation_data, so they are "
                                      "scored after every round of training. With early stopping or a "
                                      "checkpoint on that score, they decide which model is kept.",
                   "found" if event.detail.get("callbacks") else "possible")
    outside_loops = [e for e in on_test if not e.loops and e.estimator is not None]
    if len({id(e.estimator.final()) for e in outside_loops}) > 1 and not any(e.loops for e in on_test):
        report("S11", outside_loops[1].line, "More than one model is scored on the same test rows. If the best one "
                                             "is then picked, its test score is too high.", "possible")


def random_splits(flow: Flow) -> list[Event]:
    """Splits and cross-validations that pay no attention to the order of the rows."""
    out = []
    for event in flow.events:
        how = event.detail.get("how")
        if event.kind == "split" and how == "train_test_split" and event.detail.get("shuffle"):
            out.append(event)
        elif (event.kind == "cv" or how == "folds") and not event.detail.get("ordered"):
            out.append(event)
    return out


def groups_and_time(flow: Flow, report) -> None:
    random = random_splits(flow)
    # S12: a group-like column was set aside, and the split does not use groups
    ungrouped = [e for e in random if not e.detail.get("groups")]
    if flow.group_columns and ungrouped:
        column, line = flow.group_columns[0]
        report("S12", ungrouped[0].line, f"The rows are split without regard to groups, but the column '{column}' "
                                         f"(line {line}) looks like one. Rows with the same {column} can then be "
                                         f"on both sides.", "possible", column)
    # S13: features that look back in time, or rows ordered by time, and a split that mixes past and future
    for event in random:
        back = sorted((item for item in event.value.learned if item.kind == "lag"), key=lambda item: item.line)
        if back:
            report("S13", event.line, f"The rows are split without regard to time, but a feature looks back in "
                                      f"time ({back[0].name} on line {back[0].line}). The model is trained on rows "
                                      f"that come after the rows it is tested on.")
            return
    if flow.time_marks and random:
        line, sign = flow.time_marks[0]
        report("S13", random[0].line, f"The rows are split without regard to time, but the data has a time order "
                                      f"({sign} on line {line}). If the model is meant to predict later rows, "
                                      f"it must be tested on later rows.", "possible")


def columns_that_give_the_answer(flow: Flow, report) -> None:
    """S14 and S15: read from the columns a table still has when a model is trained on it."""
    for event in flow.events:
        table = event.value
        if event.kind not in ("fit", "cv") or not table.data() or table.column is not None:
            continue
        for column, line in sorted(table.derived):
            if column not in table.dropped:
                report("S14", line, f"The column '{column}' is computed from the target and is among the features "
                                    f"the model is trained on (line {event.line}).", column=column)
        if not table.whole:
            continue
        for column in sorted(flow.target_columns - table.dropped):
            report("S14", event.line, f"The target column '{column}' is not taken out of the features the model "
                                      f"is trained on.", column=column)
        if table.row_number and "index" not in table.dropped:
            report("S15", table.row_number, "reset_index() turns the row number into a column, and the model is "
                                            f"trained on it (line {event.line}).", "possible", "index")
        kept = [c for c in flow.columns if looks_like(c, ID_WORDS) and c not in table.dropped | flow.target_columns]
        for column in kept:
            report("S15", event.line, f"The column '{column}' looks like an identifier and is among the features "
                                      f"the model is trained on.", "possible", column)


def overlap(event: Event) -> bool:
    """The model was fitted on all rows and is scored on some of them."""
    fitted = event.detail.get("fitted")
    return fitted is not None and fitted.role == ALL and event.value.role in (ALL, TRAIN, TEST, VAL)


def transformer(estimator) -> bool:
    return estimator.category in ("transformer", "selector", "target_encoder") or estimator.transforms

