"""The low items from the review of the window (10 December 2026, *Window review fixes plan v3*).

U8  the side panel on Set up says what is missing instead of repeating the form;
U9  the reported score says how it may be written;
U14 a check's sentence is tidied for display (plurals, thousands, no advice said twice);
U22 the preprocessing button says what it does and why it may be off;
U23 the copied summary uses the page's names, and the report's folder can be opened;
U28 bars and outlines reach the contrast shapes need;
U29 the status line follows the step on screen;
U30 closing during a run asks first, and a mistake in the form is written under its question.
"""
import tkinter as tk
from types import SimpleNamespace

import pytest

from gui_support import import_tkinter

import_tkinter(module_level=True)

from test_gui_app import app, wait  # noqa: E402,F401  (the window fixture and its waiting helper)
from test_gui_controller import _write_case  # noqa: E402
from test_gui_findings import detect, text_of  # noqa: E402

from leakdeflator.gui import controller as ctl  # noqa: E402
from leakdeflator.gui import theme  # noqa: E402


def measure(app, n_boot="50"):
    app.n_boot.set(n_boot)
    app._quantify()
    wait(app)
    assert app.errors == []


def shown(widget) -> bool:
    return bool(widget.winfo_manager())


def luminance(colour: str) -> float:
    parts = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    parts = [p / 12.92 if p <= 0.03928 else ((p + 0.055) / 1.055) ** 2.4 for p in parts]
    return 0.2126 * parts[0] + 0.7152 * parts[1] + 0.0722 * parts[2]


def contrast(a: str, b: str) -> float:
    high, low = sorted((luminance(a), luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


# ------------------------------------------------------------------------------------- U8. the side panel
@pytest.mark.parametrize("loaded, split, target, words", [
    (False, False, False, "Still needed: your data file, how it was split and the column the model predicts."),
    (True, False, False, "Still needed: how it was split and the column the model predicts."),
    (True, True, False, "Still needed: the column the model predicts."),
    (False, True, True, "Still needed: your data file."),
    (True, True, True, "All three answers are in. Look for leaks when you are ready."),
])
def test_u8_the_panel_says_what_is_still_needed(loaded, split, target, words):
    assert ctl.still_needed(loaded, split, target) == words


def test_u8_the_panel_follows_the_form_without_repeating_it(app, tmp_path):
    assert set(app.summary_vars) == {"mode", "needed", "group"}
    assert app.summary_vars["needed"].get().startswith("Still needed: your data file")
    app.data_path.set(str(_write_case(tmp_path)))
    app._load_columns()
    wait(app)
    assert app.summary_vars["needed"].get() == "Still needed: the column the model predicts."
    app.target.set("y")
    assert app.summary_vars["needed"].get().startswith("All three answers are in.")
    assert app.summary_vars["group"].get() == ctl.NO_GROUP_NOTE      # nothing says which rows belong together
    app.group_col.set("pid")
    assert app.summary_vars["group"].get() == ""
    assert app.summary_vars["mode"].get() == "My own work"


# ------------------------------------------------------------------------------- U9. the reported score
def test_u9_the_reported_score_says_how_to_write_it(app):
    app._toggle_review()
    assert text_of(app.reported_hint) == "e.g. 0.80 or 80%"
    assert app.reported_hint.master is app.reported_entry.master


# ------------------------------------------------------------------------------ U14. tidy sentences
@pytest.mark.parametrize("message, tidy", [
    ("1 feature(s) predict the target almost on their own: 'a'.", "1 feature predicts the target almost on its own: 'a'."),
    ("3 feature(s) predict the target almost on their own: 'a', 'b', 'c'.",
     "3 features predict the target almost on their own: 'a', 'b', 'c'."),
    ("In 1 column(s), whether a cell is empty predicts the target: 'a'.",
     "In 1 column, whether a cell is empty predicts the target: 'a'."),
    ("1 identifier column(s) predict the target: 'id'.", "1 identifier column predicts the target: 'id'."),
    ("2 column(s) hold the average target per category", "2 columns hold the average target per category"),
    ("1 column(s) hold the average target per category", "1 column holds the average target per category"),
    ("x differs. 1 value(s) appear only in test.", "x differs. 1 value appears only in test."),
    ("42 groups of 'subject#' appear in both splits, covering 1199 test rows (100.0%).",
     "42 groups of 'subject#' appear in both splits, covering 1,199 test rows (100.0%)."),
    ("12500 test rows copy a training row.", "12,500 test rows copy a training row."),
])
def test_u14_a_sentence_is_tidied_for_display(message, tidy):
    assert ctl.tidy(message) == tidy


@pytest.mark.parametrize("message", [
    "The column 'sales_2024' and the file 'run 12000.csv' are left alone.",
    "Training rows run to 2024-03-01 and test rows start on 2023-11-15.",
    "A score of 0.9951 and a ratio of 1234.5 are not counts.",
    "No test row is an exact copy of a training row.",
])
def test_u14_names_dates_and_decimals_are_left_alone(message):
    assert ctl.tidy(message) == message


def test_u14_advice_the_box_gives_is_not_said_twice(app, tmp_path):
    detect(app, _write_case(tmp_path, proxy=True), group="pid")
    card = app.finding_cards["target_proxy"]
    message = app.audit.findings["target_proxy"].message
    assert "before dropping it" in message                              # the core's sentence is unchanged
    assert "before dropping it" not in card.info.sentence and "(s)" not in card.info.sentence
    assert "would not be known" in text_of(card.call)                   # the box under it says so


def test_u14_the_core_message_and_the_json_keep_their_wording(app, tmp_path):
    detect(app, _write_case(tmp_path, proxy=True), group="pid")
    assert "feature(s)" in app.audit.findings["target_proxy"].message


# ------------------------------------------------------------------------- U22. the preprocessing check
def test_u22_the_preprocessing_button_says_what_it_does(app, tmp_path):
    detect(app, _write_case(tmp_path), group="pid")
    measure(app)
    assert str(app.sensitivity_button.cget("state")) == "normal"
    assert app.sensitivity_hint.get() == ctl.SENSITIVITY_HINT


def test_u22_and_why_it_is_off():
    assert ctl.sensitivity_hint(None) == ctl.SENSITIVITY_HINT
    assert ctl.sensitivity_hint(SimpleNamespace(mode="retrain")) == ctl.SENSITIVITY_HINT
    off = ctl.sensitivity_hint(SimpleNamespace(mode="predictions"))
    assert "not offered when predictions are scored" in off


# ---------------------------------------------------------------------------------- U23. the summary
def test_u23_the_summary_uses_the_names_on_the_page(app, tmp_path):
    detect(app, _write_case(tmp_path), group="pid")
    measure(app)
    text = ctl.plain_summary(app.result)
    words, number = ctl.answer_title(app.result)
    assert text.splitlines()[0] == (words + number).strip()
    assert text.splitlines()[1] == ctl.answer_lead(app.result)
    for code in app.result.shapley:
        assert code not in text and ctl.label(code) in text
    assert f"{app.result.metric}:" not in text and f"{ctl.metric_name(app.result.metric)}: leaky" in text
    # nothing of the core's summary is left out: line for line, with names in place of codes
    core = app.result.summary().splitlines()
    assert len(text.splitlines()) == len(core) + 3
    for code in app.result.shapley:                                    # each share keeps its number
        value = next(line.split()[-1] for line in core if line.strip().startswith(code))
        assert any(line.strip().startswith(ctl.label(code)) and line.split()[-1] == value
                   for line in text.splitlines())


def test_u23_the_window_copies_that_summary(app, tmp_path):
    detect(app, _write_case(tmp_path), group="pid")
    measure(app)
    app.copy_button.invoke()
    assert app.clipboard_get() == ctl.plain_summary(app.result)
    assert app.summary.get("1.0", "end").strip() == ctl.plain_summary(app.result)


def test_u23_the_reports_folder_can_be_opened_after_an_export(app, tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr("leakdeflator.gui.app.messagebox.showinfo", lambda *a, **k: None)
    monkeypatch.setattr(ctl, "open_folder", lambda path: opened.append(str(path)) or True)
    detect(app, _write_case(tmp_path), group="pid")
    measure(app)
    assert not shown(app.open_folder_button)
    app.export_to(str(tmp_path / "out" / "report.zip"))
    wait(app)
    assert shown(app.open_folder_button)
    app.open_folder_button.invoke()
    assert opened == [str(tmp_path / "out")]
    monkeypatch.setattr(ctl, "open_folder", lambda path: False)
    app.open_folder_button.invoke()
    assert str(tmp_path / "out") in app.status.get()                   # the path is given when it cannot be opened


# ------------------------------------------------------------------------------------- U28. contrast
def test_u28_bars_and_outlines_reach_the_contrast_shapes_need():
    for bar in (theme.INFLATION, theme.INFLATION_SOFT, theme.LOWERS, theme.ACCENT):
        assert contrast(bar, theme.TRACK) >= 3
    for ground in (theme.BACKGROUND, theme.PANEL, theme.NOTE_FILL, theme.HOVER):
        assert contrast(theme.BUTTON_LINE, ground) >= 3


def test_u28_quiet_buttons_and_empty_boxes_use_that_outline(app):
    from leakdeflator.gui.widgets import CheckBox

    assert app.review_button._colours()[1] == theme.BUTTON_LINE
    box = CheckBox(app, "a column", tk.BooleanVar(value=False))
    box._draw()
    assert theme.BUTTON_LINE in [box.itemcget(item, "outline") for item in box.find_all()
                                 if box.type(item) != "text"]


# ---------------------------------------------------------------------------------- U29. the status line
def test_u29_the_status_line_follows_the_step(app, tmp_path):
    assert app.status.get() == "Start with your data file."
    detect(app, _write_case(tmp_path), group="pid")
    found = app.status.get()
    assert found.startswith("The checks are done.")
    measure(app)
    done = app.status.get()
    assert done.startswith("Done.")
    app.show_step("findings")
    assert app.status.get() == found
    app.show_step("inputs")
    assert app.status.get() == ctl.BACK_ON_SET_UP_STATUS
    app.show_step("results")
    assert app.status.get() == done


def test_u29_opening_the_step_already_on_screen_keeps_its_message(app, tmp_path):
    detect(app, _write_case(tmp_path), group="pid")
    measure(app)
    app.copy_button.invoke()
    assert app.status.get() == "Summary copied to the clipboard."
    app.show_step("results")
    assert app.status.get() == "Summary copied to the clipboard."


# ------------------------------------------------------------------------------ U30. closing, and mistakes
def test_u30_closing_during_a_run_asks_first(app, tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr("leakdeflator.gui.app.messagebox.askokcancel",
                        lambda *a, **k: asked.append(a) or False)
    closed = []
    monkeypatch.setattr(app, "destroy", lambda: closed.append(True))
    app._on_close()                                   # nothing runs: it closes without a question
    assert asked == [] and closed == [True]
    detect(app, _write_case(tmp_path), group="pid")
    app.n_boot.set("50")
    app._quantify()
    app._on_close()                                   # "Cancel": the window stays and the step goes on
    assert len(asked) == 1 and closed == [True] and not app.cancel_event.is_set()
    wait(app)
    assert app.result is not None


def load(app, path) -> None:
    app.data_path.set(str(path))
    app._load_columns()
    wait(app)


def no_split_file(app, path) -> None:
    load(app, path)
    app.target.set("y")
    app.split_mode.set("file")
    app._split_mode_changed()


def same_column_twice(app, path) -> None:
    load(app, path)
    app.target.set("y")
    app.group_col.set("y")


def a_word_for_a_number(app, path) -> None:
    load(app, path)
    app.target.set("y")
    app.n_boot.set("many")


@pytest.mark.parametrize("change, field, words", [
    (lambda app, path: None, "data", "Choose a data file."),
    (lambda app, path: app.data_path.set(str(path)), "target", "Choose the target column."),
    (no_split_file, "split", "split"),
    (same_column_twice, "target", "chosen as both"),
    (a_word_for_a_number, "options", "whole numbers"),
])
def test_u30_a_mistake_in_the_form_is_written_under_its_question(app, tmp_path, change, field, words):
    path = _write_case(tmp_path)
    change(app, path)
    app.detect_button.invoke()
    wait(app)
    app.update()
    wait(app)
    assert app.errors == []                                             # no pop-up
    assert app.form_error is not None and app.form_error[0] == field and words in app.form_error[1]
    place = "more" if field == "options" else field
    assert shown(app.form_notes[place]) and words in text_of(app.form_notes[place])
    assert app.status.get() == ctl.FORM_ERROR_STATUS and app.step == "inputs"
    if field == "options":
        assert app.advanced_open                                        # the field is brought into view


def test_u30_the_note_goes_when_an_answer_changes(app, tmp_path):
    app.data_path.set(str(_write_case(tmp_path)))
    app.detect_button.invoke()
    wait(app)
    app.update()
    assert shown(app.form_notes["target"])
    app.target.set("y")
    assert app.form_error is None and not shown(app.form_notes["target"])


def test_u30_the_request_names_the_field():
    request = ctl.AuditRequest(data_path="", target="y", split_column="split")
    assert request.problem() == ("data", "Choose a data file.")
    with pytest.raises(Exception, match="Choose a data file."):
        request.validate()


def test_u30_suggesting_groups_too_early_is_a_note_not_a_pop_up(app):
    app.suggest_button.invoke()
    assert app.errors == [] and app.form_error[0] == "target"


# ------------------------------------------------------- a fault of #27, found while capturing these changes
def test_the_reported_score_fields_are_on_screen_in_a_review(app):
    """Since #27 the row of the reported score had no width of its own, so its two fields were never laid out
    and a reviewer could not type the score."""
    app.deiconify()
    app.update()
    if app.winfo_width() < round(ctl.SMALLEST_SIZE[0] * theme.SCALE):
        pytest.skip("this screen is smaller than the smallest window the form is laid out for")
    app._toggle_review()
    for _ in range(5):
        app.update()
    assert app.reported_entry.winfo_ismapped() and app.reported_combo.winfo_ismapped()
    assert app.reported_entry.winfo_width() > 40 and app.reported_hint.winfo_ismapped()


def test_parts_that_stack_when_narrow_are_laid_out_before_their_holder_has_a_width(app):
    holder = tk.Frame(app)
    first, second = tk.Label(holder, text="one"), tk.Label(holder, text="two")
    app._stack_when_narrow(holder, [(first, False), (second, False)])
    assert first.winfo_manager() == "pack" and second.winfo_manager() == "pack"


def test_u30_the_status_line_does_not_point_at_a_note_that_is_gone(app, tmp_path):
    app.detect_button.invoke()
    assert app.status.get() == ctl.FORM_ERROR_STATUS
    app.data_path.set(str(_write_case(tmp_path)))
    assert app.form_error is None and app.status.get() != ctl.FORM_ERROR_STATUS


def test_u23_after_an_export_the_note_says_where_it_went(app, tmp_path, monkeypatch):
    monkeypatch.setattr("leakdeflator.gui.app.messagebox.showinfo", lambda *a, **k: None)
    detect(app, _write_case(tmp_path), group="pid")
    measure(app)
    assert text_of(app.export_note) == ctl.EXPORT_NOTE
    app.export_to(str(tmp_path / "report.zip"))
    wait(app)
    assert text_of(app.export_note) == "Saved report.zip. Unzip it and open report.html first."
    app.start_over()
    assert text_of(app.export_note) == ctl.EXPORT_NOTE and not shown(app.open_folder_button)


def test_u29_set_up_says_when_the_three_answers_are_in(app, tmp_path):
    load(app, _write_case(tmp_path))
    app.target.set("y")
    app._detect()
    wait(app)
    app.start_over()
    load(app, _write_case(tmp_path))
    assert ctl.resting_status("inputs", loaded=True, checked=False) == ctl.ANSWERING_STATUS
    app.target.set("y")
    assert app._resting_status("inputs") == ctl.READY_STATUS


def test_u29_the_line_on_set_up_keeps_up_with_the_answers(app, tmp_path):
    load(app, _write_case(tmp_path))
    assert app.status.get() == ctl.ANSWERING_STATUS
    app.target.set("y")
    assert app.status.get() == ctl.READY_STATUS
    app.target.set("")
    assert app.status.get() == ctl.ANSWERING_STATUS


# ------------------------------------------------------------------- parts that stack on a narrow window
def stacking(app, monkeypatch, scroll_area=600):
    """Two labels in a holder whose width the test sets, and the function that fits them."""
    holder = tk.Frame(app)
    first, second = tk.Label(holder, text="one"), tk.Label(holder, text="two")
    width = {"holder": 1000}
    monkeypatch.setattr(holder, "winfo_width", lambda: width["holder"], raising=False)
    monkeypatch.setattr(app.inputs_scroll.canvas, "winfo_width", lambda: scroll_area, raising=False)
    fit = app._stack_when_narrow(holder, [(first, False), (second, False)])

    def side_at(pixels):
        width["holder"] = pixels
        fit()
        return first.pack_info()["side"]
    return side_at


def test_parts_stack_when_their_holder_is_too_narrow_for_them(app, monkeypatch):
    side_at = stacking(app, monkeypatch)
    assert side_at(1000) == "left"
    assert side_at(5) == "top"
    assert side_at(1000) == "left"


def test_parts_do_not_stack_while_the_scroll_area_has_no_width(app, monkeypatch):
    # A hidden window on Windows: the form is as wide as its content asks, and stacking by that width made
    # the layout go back and forth for ever (the Windows checks of #29 timed out on it).
    side_at = stacking(app, monkeypatch, scroll_area=1)
    assert side_at(5) == "left"


def test_parts_that_keep_flipping_stay_stacked_until_the_window_is_resized(app, monkeypatch):
    side_at = stacking(app, monkeypatch)
    for _ in range(2):
        assert side_at(5) == "top"
        assert side_at(1000) == "left"
    assert side_at(5) == "top"
    assert side_at(1000) == "top"                              # the fifth change of mind is not followed
    monkeypatch.setattr(app, "winfo_width", lambda: 1234, raising=False)
    assert side_at(1000) == "left"                             # a resized window is judged afresh


# --------------------------------------------------------------- left open by #29: a heading that was cut off
def test_no_question_is_cut_off_in_the_smallest_window(app):
    """With the scroll bar showing, "How was it split into training and test rows?" was 15 pixels wider than
    its place at the smallest window size, and lost its question mark."""
    width, height = (round(side * theme.SCALE) for side in ctl.SMALLEST_SIZE)
    app.deiconify()
    app.geometry(f"{width}x{height}")
    for _ in range(10):
        app.update()
    if app.winfo_width() != width:
        pytest.skip("this screen cannot show the window at its smallest size")
    assert app.questions
    for question in app.questions:
        assert question.winfo_reqwidth() <= question.master.winfo_width(), question.cget("text")
