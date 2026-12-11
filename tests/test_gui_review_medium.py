"""The medium items from the review of the window (10 December 2026, *Window review fixes plan v2*).

Set up:        U4 nothing is cut off at the smallest size, U5 "Choose file" keeps its width, U6 the advanced
               options speak in words, U7 a 'row_id' column is used to match the rows.
What we find:  U11 every tick leaves a column out, U12 the side panel names what waits for the user,
               U13 the status line wraps, U15 the checks report progress and can be cancelled.
The answer:    U18 "With the leaks fixed" everywhere, U19 one plain sentence with the details folded,
               U20 a sentence when leaks mask or overlap, U21 a share below zero is drawn to the left.
Across:        U25 keyboard focus and keys, U26 a scale for high-resolution Windows screens.
"""
import threading
import tkinter as tk
from pathlib import Path
from tkinter import font as tkfont
from tkinter import ttk
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from gui_support import import_tkinter

import_tkinter(module_level=True)

from test_gui_app import app, wait  # noqa: E402,F401  (the window fixture and its waiting helper)
from test_gui_controller import _write_case  # noqa: E402
from test_gui_findings import detect, text_of  # noqa: E402

from leakdeflator import Audit  # noqa: E402
from leakdeflator.core.errors import AuditCancelled  # noqa: E402
from leakdeflator.gui import controller as ctl  # noqa: E402
from leakdeflator.gui import theme  # noqa: E402
from leakdeflator.gui.app import SHORTCUT_KEY  # noqa: E402
from leakdeflator.gui.widgets import CheckBox, PillButton  # noqa: E402


def measure(app, n_boot="50"):
    app.n_boot.set(n_boot)
    app._quantify()
    wait(app)
    assert app.errors == []


def descendants(widget):
    for child in widget.winfo_children():
        yield child
        yield from descendants(child)


def show_at(app, size):
    app.deiconify()
    app.geometry(size)
    for _ in range(4):
        app.update()


def open_everything(app, path):
    app.data_path.set(str(path))
    app._load_columns()
    wait(app)
    app.target.set("y")
    app._toggle_review()
    app._toggle_extras()
    app.toggle_advanced()


# ------------------------------------------------------------------------------------- U4, U5. smallest size
def test_u4_u5_nothing_on_set_up_is_cut_off_at_the_smallest_size(app, tmp_path):
    open_everything(app, _write_case(tmp_path))
    show_at(app, "980x680")
    column = app.inputs_tab
    right = column.winfo_rootx() + column.winfo_width()
    for widget in descendants(column):
        if not widget.winfo_ismapped():
            continue
        if isinstance(widget, (PillButton, ttk.Button)):
            assert widget.winfo_width() >= widget.winfo_reqwidth() - 1, widget
            assert widget.winfo_rootx() + widget.winfo_width() <= right + 1, widget
    for entry in (app.split_entry, app.predictions_entry, app.script_entry, app.data_entry):
        if entry.winfo_ismapped():
            assert entry.winfo_width() >= 80


def test_u4_the_two_buttons_sit_side_by_side_when_there_is_room(app):
    show_at(app, f"{min(1400, app.winfo_screenwidth() - 40)}x{min(860, app.winfo_screenheight() - 100)}")
    holder = app.review_button.master
    room = holder.winfo_width() >= app.review_button.winfo_reqwidth() + app.extras_button.winfo_reqwidth() + 12
    same_row = app.review_button.winfo_rooty() == app.extras_button.winfo_rooty()
    assert same_row == room                                   # side by side exactly when both fit


def test_u4_hints_wrap_with_the_column(app, tmp_path):
    open_everything(app, _write_case(tmp_path))
    app.split_mode.set("file")
    app._split_mode_changed()
    show_at(app, "980x680")
    assert 0 < int(float(str(app.split_hint.cget("wraplength")))) <= app.inputs_tab.winfo_width()


# --------------------------------------------------------------------------------- U6. options in words
@pytest.mark.parametrize("kind, code, words", [
    ("metric", "auto", "Automatic (default)"), ("metric", "r2", "R²"), ("metric", "roc_auc", "ROC AUC"),
    ("model", "boosting", "Gradient boosting (default)"), ("model", "linear", "Linear model"),
    ("ci_method", "bca", "BCa (default)"), ("ci_method", "percentile", "Percentile"),
])
def test_u6_each_option_has_words_and_keeps_its_code(kind, code, words):
    assert ctl.choice_label(kind, code) == words
    assert ctl.choice_code(kind, words) == code


def test_u6_every_choice_has_words():
    for kind, codes in (("metric", ctl.METRIC_CHOICES), ("model", ctl.MODEL_CHOICES),
                        ("ci_method", ctl.CI_METHOD_CHOICES)):
        labels = [ctl.choice_label(kind, code) for code in codes]
        assert len(set(labels)) == len(codes) and all("_" not in label for label in labels)


def test_u6_the_drop_downs_show_words_and_the_form_keeps_codes(app):
    assert app.model_combo.get() == "Gradient boosting (default)"
    assert app.ci_combo.get() == "BCa (default)"
    app.model_combo.set("Linear model")
    app.model_combo.event_generate("<<ComboboxSelected>>")
    assert app.model.get() == "linear"
    app.metric.set("r2")                                      # code set elsewhere: the words follow
    assert app.metric_combo.get() == "R²"
    assert app.request().model == "linear" and app.request().metric == "r2"


def test_u6_the_reported_metric_is_in_words_too(app):
    app._toggle_review()
    app.reported_combo.set("ROC AUC")
    app.reported_combo.event_generate("<<ComboboxSelected>>")
    assert app.reported_metric.get() == "roc_auc"


def test_u6_the_captions_are_plain(app):
    captions = [text_of(w) for w in app.advanced_body.winfo_children() if isinstance(w, tk.Label)]
    assert "Bootstrap samples (for the ranges)" in captions
    assert "Repeats with other random splits" in captions
    assert any(c.startswith("For experts.") for c in captions)


# --------------------------------------------------------------------------------------- U7. row_id
def test_u7_a_row_id_column_is_used_to_match_the_rows(app, tmp_path):
    data = pd.read_csv(_write_case(tmp_path))
    data.insert(0, "row_id", np.arange(len(data)) + 1000)
    data.to_csv(tmp_path / "with_ids.csv", index=False)
    app.data_path.set(str(tmp_path / "with_ids.csv"))
    app._load_columns()
    wait(app)
    assert app.id_col.get() == "row_id"
    assert "row_id" in app.data_note.get()


def test_u7_no_row_id_column_leaves_the_choice_empty(app, tmp_path):
    app.data_path.set(str(_write_case(tmp_path)))
    app._load_columns()
    wait(app)
    assert app.id_col.get() == ctl.NONE


# ------------------------------------------------------------------------------ U11, U12. your call
def test_u11_every_tick_leaves_a_column_out():
    for leak in ("target_proxy", "id_leakage", "missingness_proxy"):
        one, several = ctl.call_text(leak, 1), ctl.call_text(leak, 2)
        assert "tick it to leave it out" in one.lower()
        assert "tick" in several.lower() and "leave" in several.lower() and "out" in several.lower()
    assert "Would this column be known" not in ctl.call_text("target_proxy", 1)


def test_u12_the_side_panel_names_what_waits_for_the_user(tmp_path):
    request = ctl.AuditRequest(data_path=str(_write_case(tmp_path, proxy=True)), target="y",
                               split_column="split", group_col="pid", n_boot=0, n_repeats=0)
    audit = ctl.build_audit(request)
    audit.detect()
    head, _, text = ctl.next_step(audit, [])
    assert head == "2 leaks to fix" and "Waiting for your call: target proxies." in text
    assert "Tick a column on the left to count it in." in text
    _, _, text = ctl.next_step(audit, ["leaky_flag"])
    assert "Waiting for your call" not in text


# ------------------------------------------------------------------------------------- U13. status line
@pytest.mark.parametrize("size", ["1180x800", "980x680"])
def test_u13_the_status_line_wraps_instead_of_running_under_the_button(app, tmp_path, size):
    detect(app, _write_case(tmp_path, proxy=True), group="pid")
    show_at(app, size)
    label = app.status_label
    assert abs(int(float(str(label.cget("wraplength")))) - label.winfo_width()) <= 2
    assert label.winfo_rootx() + label.winfo_width() <= app.action_bar.winfo_rootx() + 1


# ---------------------------------------------------------------------------------- U15. detection progress
def _audit(tmp_path):
    return Audit.from_files(_write_case(tmp_path), split="split", target="y", group_col="pid", seed=42)


def test_u15_the_hooks_change_no_finding(tmp_path):
    plain = _audit(tmp_path).detect()
    seen = []
    hooked = _audit(tmp_path).detect(progress=lambda f, m: seen.append((f, m)), cancel=threading.Event())
    assert [(f.leak_type, f.detected, f.n_affected, f.message) for f in plain] == \
           [(f.leak_type, f.detected, f.n_affected, f.message) for f in hooked]
    fractions = [f for f, _ in seen]
    assert fractions == sorted(fractions) and fractions[-1] == pytest.approx(1.0)
    assert all(" of " in message for _, message in seen)


def test_u15_a_set_cancel_stops_the_checks(tmp_path):
    stop = threading.Event()
    stop.set()
    with pytest.raises(AuditCancelled):
        _audit(tmp_path).detect(cancel=stop)


def test_u15_the_window_can_cancel_the_checks(app, tmp_path):
    app.data_path.set(str(_write_case(tmp_path)))
    app._load_columns()
    wait(app)
    app.target.set("y")
    app._detect()
    assert str(app.cancel_button.cget("state")) == "normal"
    app._cancel()
    wait(app)
    assert app.step == "inputs" and "findings" not in app.reachable
    assert app.status.get() == "Cancelled."


# --------------------------------------------------------------------------------- U18, U19. the answer
def fake(shapley, inflation=None, interactions=None, estimand="own_work"):
    total = sum(shapley.values()) if inflation is None else inflation
    return SimpleNamespace(shapley=shapley, inflation=total, interactions=interactions or {}, estimand=estimand,
                           interval=None, game=SimpleNamespace(alone={}, leave_one_out={}))


def test_u18_the_fixed_score_is_never_called_real(tmp_path):
    request = ctl.AuditRequest(data_path=str(_write_case(tmp_path)), target="y", split_column="split",
                               group_col="pid", n_boot=0, n_repeats=0)
    audit = ctl.build_audit(request)
    audit.detect()
    tiles = ctl.score_tiles(audit.quantify(n_boot=0, n_repeats=0))
    assert [t.label for t in tiles] == ["Looked like", "With the leaks fixed", "Difference"]


@pytest.mark.parametrize("estimand, start", [
    ("own_work", "Scored with LeakDeflator's own model, retrained after each fix."),
    ("reviewer_filter", "Their own predictions, scored only on the test rows that survive the fixes;"),
    ("reviewer_surrogate", "A stand-in model trained on their split, then on the fixed one;"),
])
def test_u19_one_plain_sentence_by_mode(estimand, start):
    words = ctl.estimand_text(SimpleNamespace(estimand=estimand))
    assert words.startswith(start) and "Estimand" not in words
    assert ctl.estimand_detail(SimpleNamespace(estimand=estimand)).startswith("Estimand: ")


def test_u19_the_details_are_folded_until_asked_for(app, tmp_path):
    detect(app, _write_case(tmp_path), group="pid")
    measure(app)
    assert not app.details_box.winfo_manager()
    app.details_toggle.invoke()
    assert app.details_box.winfo_manager()
    shown = [text_of(w) for w in descendants(app.details_box) if isinstance(w, tk.Label)]
    assert any(s.startswith("Estimand: ") for s in shown) and "Metric" in shown


# ------------------------------------------------------------------------------- U20. how the leaks combine
def test_u20_leaks_that_mask_each_other_get_a_sentence():
    result = fake({"group_leakage": 0.945, "target_proxy": 0.837}, 1.781,
                  {("group_leakage", "target_proxy"): 1.617})
    assert ctl.combination_sentence(result) == ("Fixing group leakage or target proxies alone barely changes the "
                                                "score; the inflation shows when both are fixed.")


def test_u20_leaks_that_overlap_get_a_sentence():
    result = fake({"group_leakage": 0.1, "exact_duplicates": 0.05}, 0.15,
                  {("group_leakage", "exact_duplicates"): -0.12})
    assert ctl.combination_sentence(result) == ("Group leakage and exact duplicates overlap: fixing either one "
                                                "already removes most of what both did.")


def test_u20_a_small_interaction_gets_no_sentence():
    result = fake({"group_leakage": 0.1, "exact_duplicates": 0.05}, 0.15,
                  {("group_leakage", "exact_duplicates"): 0.01})
    assert ctl.combination_sentence(result) == ""


# ----------------------------------------------------------------------------------- U21. negative shares
def test_u21_a_share_below_zero_is_drawn_to_the_left():
    bars = ctl.share_bars(fake({"group_leakage": 0.1, "exact_duplicates": -0.05}))
    assert [(b.name, b.part, b.kind) for b in bars] == [("Group leakage", 1.0, "main"),
                                                       ("Exact duplicates", -0.5, "lowers")]
    assert all(b.diverging for b in bars)


def test_u21_only_positive_shares_are_drawn_as_before():
    bars = ctl.share_bars(fake({"group_leakage": 0.3, "exact_duplicates": 0.1}))
    assert [b.part for b in bars] == pytest.approx([0.75, 0.25]) and not any(b.diverging for b in bars)


def test_u21_a_lowering_share_is_grey_not_the_accent():
    from leakdeflator.gui.app import BAR_COLOURS

    assert BAR_COLOURS["lowers"] not in (theme.ACCENT, theme.INFLATION, theme.INFLATION_SOFT)


# ------------------------------------------------------------------------------------------ U25. keyboard
def give_focus(widget) -> None:
    """Put the keyboard on `widget` the same way on every system.

    Tk moves the focus at once only when the widget is already on screen. Asked earlier, it waits for an event
    that macOS never sends, and a key sent to a window without the focus is dropped without a word. A test
    machine also may not make this window the active one, so the focus is forced, not asked for.
    """
    for _ in range(20):
        widget.update()
        if widget.winfo_ismapped():
            break
    widget.focus_force()
    widget.update()


def press(app, key: str) -> None:
    """Send a key to the window, as `<Escape>` or `Return` with the system's shortcut key held."""
    give_focus(app)
    app.event_generate(key if key.startswith("<") else f"<{SHORTCUT_KEY}-{key}>")
    app.update()


def test_u25_tick_boxes_show_keyboard_focus(app):
    holder = tk.Toplevel(app)
    box = CheckBox(holder, "a column", tk.BooleanVar(value=False))
    box.pack()
    app.deiconify()
    assert not box.find_withtag("focus")                      # no ring until the keyboard is on the box
    give_focus(box)
    assert box.find_withtag("focus")
    box.event_generate("<Return>")
    assert box.variable.get() is True
    give_focus(app)
    assert not box.find_withtag("focus")                      # and the ring goes when the keyboard leaves
    assert isinstance(app.advanced_button, PillButton) and int(app.advanced_button.cget("takefocus")) == 1


def test_u25_keys_run_the_main_button_cancel_and_open_steps(app, tmp_path):
    app.deiconify()
    runs, run = [], app.detect_button.command
    app.detect_button.configure(command=lambda: (runs.append(1), run()))
    press(app, "Return")
    assert runs == [1]                                         # the step's main button ran, once
    assert app.form_error == ("data", "Choose a data file.")   # written in the form, not in a pop-up
    detect(app, _write_case(tmp_path), group="pid")
    press(app, "Key-1")
    assert app.step == "inputs"
    press(app, "Key-2")
    assert app.step == "findings"
    app._quantify()
    press(app, "<Escape>")
    wait(app)
    assert app.status.get() == "Cancelled." or app.result is not None


# ------------------------------------------------------------------------------------------ U26. scale
def test_u26_the_scale_is_one_except_on_windows(monkeypatch):
    root = SimpleNamespace(winfo_fpixels=lambda _: 144.0)
    monkeypatch.delenv("LEAKDEFLATOR_UI_SCALE", raising=False)
    monkeypatch.setattr(theme.sys, "platform", "win32")
    assert theme.ui_scale(root) == 1.5
    monkeypatch.setattr(theme.sys, "platform", "darwin")
    assert theme.ui_scale(SimpleNamespace(winfo_fpixels=lambda _: 72.0)) == 1.0
    monkeypatch.setattr(theme.sys, "platform", "linux")
    assert theme.ui_scale(root) == 1.0
    monkeypatch.setenv("LEAKDEFLATOR_UI_SCALE", "1.25")
    assert theme.ui_scale(root) == 1.25


@pytest.fixture
def scaled(monkeypatch):
    from gui_support import start_window
    from leakdeflator.gui.app import App

    monkeypatch.setenv("LEAKDEFLATOR_UI_SCALE", "1.5")
    window = start_window(App)
    window.errors = []
    window._error = window.errors.append
    yield window
    window.destroy()
    monkeypatch.delenv("LEAKDEFLATOR_UI_SCALE")


def test_u26_text_and_the_sizes_that_hold_it_grow_with_the_scale(scaled):
    window = scaled
    assert theme.SCALE == 1.5
    assert tkfont.nametofont("LDBody", root=window).cget("size") == -21
    assert int(window.detect_button.cget("height")) == 72
    for button in (window.detect_button, window.review_button, window.extras_button):
        assert int(button.cget("height")) >= tkfont.nametofont("LDButton", root=window).metrics("linespace") + 8
    window.update()
    assert window.winfo_children()[0].winfo_reqwidth() == theme.px(190)      # the side bar


def test_u26_the_scale_goes_back_to_one(app):
    assert theme.SCALE == 1.0 and tkfont.nametofont("LDBody", root=app).cget("size") == -14


def test_u21_the_html_report_keeps_a_lowering_share_visible():
    from leakdeflator.io.summary import _share_bars

    page = _share_bars(fake({"group_leakage": 0.1, "exact_duplicates": -0.05}))
    assert 'style="width:50.0%"' in page and 'style="width:100.0%"' in page


def test_u4_page_titles_wrap_instead_of_being_cut(app, tmp_path):
    detect(app, _write_case(tmp_path, proxy=True), group="pid")
    show_at(app, "980x680")
    head = app.page_titles["findings"][0]
    body = app.findings_tab
    assert head.winfo_rootx() + head.winfo_width() <= body.winfo_rootx() + body.winfo_width() + 1
    assert head.winfo_height() > tkfont.nametofont("LDTitle", root=app).metrics("linespace") * 1.5  # two lines
