"""The set-up step: three plain questions, a panel that repeats the answers, and the rarer things behind buttons.

Every control of the old form is still there, and the audit request built from the form is unchanged.
"""
from gui_support import import_tkinter

import_tkinter(module_level=True)

from test_gui_app import app, wait  # noqa: E402,F401
from test_gui_controller import _write_case  # noqa: E402

from leakdeflator.gui import controller as ctl  # noqa: E402


def shown(widget) -> bool:
    return bool(widget.winfo_manager())


def test_the_three_questions_are_asked_in_plain_words(app):
    assert [label.cget("text") for label in app.questions] == [
        "Where is your data?", "How was it split into training and test rows?",
        "Which column does the model predict?"]


def test_a_question_gets_its_tick_once_it_is_answered(app, tmp_path):
    assert [mark.done for mark in app.marks] == [False, False, False]
    app.data_path.set(str(_write_case(tmp_path)))
    app._load_columns()
    wait(app)
    assert [mark.done for mark in app.marks] == [True, True, False]      # the split column was guessed
    app.target.set("y")
    assert [mark.done for mark in app.marks] == [True, True, True]
    app.split_mode.set("file")
    app._split_mode_changed()
    assert not app.marks[1].done                                         # no split file chosen yet
    app.split_file.set("split.csv")
    assert app.marks[1].done


def test_the_panel_says_what_the_form_still_lacks(app, tmp_path):
    # Since the review of 10 December 2026 the panel no longer repeats the answers (the ticks on the questions
    # show those); it says who is audited and what is still missing.
    assert app.summary_vars["needed"].get().startswith("Still needed: your data file")
    path = _write_case(tmp_path)
    app.data_path.set(str(path))
    app._load_columns()
    wait(app)
    app.target.set("y")
    app.group_col.set("pid")
    assert app.summary_vars["needed"].get().startswith("All three answers are in.")
    assert app.summary_vars["group"].get() == ""
    assert app.summary_vars["mode"].get() == "My own work"
    app.group_col.set(ctl.NONE)
    assert app.summary_vars["group"].get() == ctl.NO_GROUP_NOTE
    app.split_mode.set("file")
    app._split_mode_changed()
    assert app.summary_vars["needed"].get() == "Still needed: how it was split."
    app.split_file.set(str(tmp_path / "my_split.csv"))
    assert app.summary_vars["needed"].get().startswith("All three answers are in.")


def test_only_the_split_field_that_applies_is_shown(app):
    app.split_mode.set("column")
    app._split_mode_changed()
    assert shown(app.split_combo) and not shown(app.split_file_row)
    assert app.split_kind.get() == "In a column of the data"
    app.split_kind.set("In a separate file")           # the user picks the other kind in the drop-down
    app._split_kind_chosen()
    assert app.split_mode.get() == "file"
    assert shown(app.split_file_row) and not shown(app.split_combo)
    assert str(app.split_entry.cget("state")) == "normal"


def test_a_review_is_one_button_away(app):
    assert not shown(app.reported_row) and not app.review_button.cget("selected")
    app.review_button.invoke()
    assert app.review_mode.get() == "review"
    assert shown(app.reported_row) and app.review_button.cget("selected")
    assert str(app.reported_entry.cget("state")) == "normal"
    assert app.summary_vars["mode"].get() == "Someone else's result"
    app.review_button.invoke()
    assert app.review_mode.get() == "own" and not shown(app.reported_row)


def test_predictions_and_the_script_are_one_button_away(app):
    assert not shown(app.extras_row) and not app.extras_button.cget("selected")
    app.extras_button.invoke()
    assert shown(app.extras_row) and app.extras_button.cget("selected")
    app.extras_button.invoke()
    assert not shown(app.extras_row)
    app.script_path.set("train.py")                    # a file set from elsewhere opens the fields: nothing is hidden
    assert shown(app.extras_row)


def test_the_advanced_options_are_folded_away_until_asked_for(app):
    assert not app.advanced_open and not shown(app.advanced_body)
    app.toggle_advanced()
    assert app.advanced_open and shown(app.advanced_body)
    app.toggle_advanced()
    assert not shown(app.advanced_body)


def test_every_control_of_the_old_form_is_still_there(app):
    assert set(app.role_combos) == {"target", "group", "time", "id", "batch"}
    for name in ("metric_combo", "model_combo", "n_boot_box", "ci_combo", "n_repeats_box", "seed_box",
                 "date_format_entry", "suggest_button", "detect_button", "data_entry", "predictions_entry",
                 "script_entry", "reported_entry", "reported_combo", "split_combo", "split_entry", "split_button"):
        assert getattr(app, name).winfo_exists(), name
    assert app.detect_button.cget("kind") == "primary"
    assert app.detect_button.cget("text") == "Look for leaks"


def test_the_form_still_builds_the_same_request(app, tmp_path):
    path = _write_case(tmp_path)
    app.data_path.set(str(path))
    app._load_columns()
    wait(app)
    app.target.set("y")
    app.group_col.set("pid")
    request = app.request()
    assert (request.data_path, request.target, request.split_column, request.split_file) == (str(path), "y", "split", None)
    assert (request.group_col, request.time_col, request.id_col, request.batch_col) == ("pid", None, None, None)
    assert (request.metric, request.model, request.n_boot, request.n_repeats, request.seed) == ("auto", "boosting", 2000, 5, 42)
    assert not request.review and request.predictions_path is None and request.script_path is None


def test_the_data_file_says_what_was_read(app, tmp_path):
    assert app.data_note.get() == ""
    app.data_path.set(str(_write_case(tmp_path)))
    app._load_columns()
    wait(app)
    rows, columns = app.table_info.n_rows, len(app.table_info.columns)
    assert app.data_note.get() == f"{rows:,} rows and {columns} columns read"


def test_each_step_has_its_own_buttons_in_the_footer(app):
    assert shown(app.actions["inputs"]) and not shown(app.actions["findings"]) and not shown(app.actions["results"])
    app.reachable.add("findings")
    app.show_step("findings")
    assert shown(app.actions["findings"]) and not shown(app.actions["inputs"])
    assert app.quantify_button.cget("kind") == "primary"


def test_the_main_button_can_be_switched_off_like_any_button(app):
    app.detect_button.configure(state="disabled")
    assert str(app.detect_button.cget("state")) == "disabled"
    calls = []
    app.detect_button.configure(command=lambda: calls.append(1))
    app.detect_button.invoke()
    assert calls == []
    app.detect_button.configure(state="normal")
    app.detect_button.invoke()
    assert calls == [1]


def test_the_progress_bar_is_shown_only_while_something_runs(app, tmp_path):
    assert not shown(app.progress_bar)
    app.data_path.set(str(_write_case(tmp_path)))
    app._load_columns()
    assert app.busy and shown(app.progress_bar)
    wait(app)
    assert not shown(app.progress_bar)
