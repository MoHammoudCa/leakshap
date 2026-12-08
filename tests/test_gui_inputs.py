"""The Inputs step: what the user sees first.

Files and columns come first. A field that does not apply is not shown, and the options that are rarely
changed are folded away. Every control of the old form is still there.
"""
from gui_support import import_tkinter

import_tkinter(module_level=True)

from test_gui_app import app, wait  # noqa: E402,F401
from test_gui_controller import _write_case  # noqa: E402


def shown(widget) -> bool:
    return bool(widget.winfo_manager())


def test_the_reported_score_is_asked_for_only_in_a_review(app):
    assert not shown(app.reported_row)
    app.review_mode.set("review")
    app._review_changed()
    assert shown(app.reported_row)
    assert str(app.reported_entry.cget("state")) == "normal"
    app.review_mode.set("own")
    app._review_changed()
    assert not shown(app.reported_row)


def test_only_the_split_field_that_applies_is_shown(app):
    app.split_mode.set("column")
    app._split_mode_changed()
    assert shown(app.split_combo) and not shown(app.split_file_row)
    app.split_mode.set("file")
    app._split_mode_changed()
    assert shown(app.split_file_row) and not shown(app.split_combo)
    assert str(app.split_entry.cget("state")) == "normal"


def test_the_advanced_options_are_folded_away_until_asked_for(app):
    assert not app.advanced_open and not shown(app.advanced_body)
    app.toggle_advanced()
    assert app.advanced_open and shown(app.advanced_body)
    assert app.advanced_button.cget("text") == "Hide"
    app.toggle_advanced()
    assert not shown(app.advanced_body) and app.advanced_button.cget("text") == "Show"


def test_the_folded_options_say_what_they_are_set_to(app):
    assert app.advanced_summary.get() == "Metric auto · boosting model · 2000 bootstrap samples · 5 seed repeats · seed 42"
    app.n_boot.set("500")
    app.model.set("linear")
    assert "linear model · 500 bootstrap samples" in app.advanced_summary.get()


def test_every_control_of_the_old_form_is_still_there(app):
    assert set(app.role_combos) == {"target", "group", "time", "id", "batch"}
    for name in ("metric_combo", "model_combo", "n_boot_box", "ci_combo", "n_repeats_box", "seed_box",
                 "date_format_entry", "suggest_button", "detect_button", "data_entry", "predictions_entry",
                 "script_entry", "reported_entry", "reported_combo", "split_combo", "split_entry", "split_button"):
        assert getattr(app, name).winfo_exists(), name
    assert app.detect_button.cget("style") == "Accent.TButton"
    assert app.detect_button.cget("text") == "Detect leaks"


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
    assert app.quantify_button.cget("style") == "Accent.TButton"


def test_the_progress_bar_is_shown_only_while_something_runs(app, tmp_path):
    assert not shown(app.progress_bar)
    app.data_path.set(str(_write_case(tmp_path)))
    app._load_columns()
    assert app.busy and shown(app.progress_bar)
    wait(app)
    assert not shown(app.progress_bar)
