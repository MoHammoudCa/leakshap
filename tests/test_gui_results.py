"""The third step of the window: the answer.

The title is the answer in one sentence. Under it are the three numbers, then one bar per leak that shows what
it accounts for. What can be taken away (the report, the summary, the preprocessing check) is on the right.
"""
import math

import pytest

from gui_support import import_tkinter

import_tkinter(module_level=True)

from test_gui_app import app, wait  # noqa: E402,F401  (the window fixture and its waiting helper)
from test_gui_controller import _write_case  # noqa: E402
from test_gui_findings import detect, text_of  # noqa: E402

from leakdeflator.gui import controller as ctl  # noqa: E402
from leakdeflator.gui import theme  # noqa: E402
from leakdeflator.gui.widgets import CheckBox, PillButton, ScrollFrame  # noqa: E402


@pytest.fixture
def answered(app, tmp_path):
    detect(app, _write_case(tmp_path), group="pid")
    app.n_boot.set("50")
    app._quantify()
    wait(app)
    assert app.errors == [] and app.step == "results"
    return app


def test_the_title_is_the_answer(answered):
    app, result = answered, answered.result
    head, lead = app.page_titles["results"]
    assert text_of(head) == "With the leaks fixed, the score drops to "
    assert text_of(app.answer_number) == ctl.fmt(result.corrected)
    assert str(app.answer_number.cget("foreground")) == theme.INFLATION
    assert text_of(lead) == ctl.answer_lead(result)


def test_the_three_numbers_and_their_small_print(answered):
    app, result = answered, answered.result
    assert {kind: var.get() for kind, var in app.tile_vars.items()} == {
        "leaky": ctl.fmt(result.leaky), "corrected": ctl.fmt(result.corrected),
        "inflation": ctl.fmt(result.inflation, True)}
    assert all(" to " in var.get() for var in app.tile_intervals.values())
    assert app.estimand_text.get() == ctl.estimand_text(result)
    assert dict(app.facts)["Metric"] == "ROC AUC" and "Intervals" in dict(app.facts)


def test_one_bar_per_leak_shows_what_it_accounts_for(answered):
    app, result = answered, answered.result
    assert [bar.name for bar in app.share_bars] == [row[0] for row in ctl.share_rows(result)]
    assert math.isclose(sum(bar.part for bar in app.share_bars), 1.0, abs_tol=1e-9)
    assert len(app.bar_canvases) == len(result.shapley)
    assert len(app.interaction_lines) == len(result.interactions) == 1
    assert "Exact duplicates" in app.interaction_lines[0] or "Group leakage" in app.interaction_lines[0]
    assert isinstance(app.results_scroll, ScrollFrame)


def test_what_to_take_away_is_on_the_right(answered, monkeypatch):
    app = answered
    assert isinstance(app.export_button, PillButton) and app.export_button.cget("kind") == "primary"
    assert app.export_button.cget("text") == "Export the report"
    assert str(app.export_button.cget("state")) == "normal"
    assert str(app.sensitivity_button.cget("state")) == "normal"
    assert isinstance(app.copy_inputs_box, CheckBox) and app.copy_inputs.get() is False

    app.copy_button.invoke()
    assert app.clipboard_get() == ctl.plain_summary(app.result)     # the core's summary, in the page's names
    assert app.summary.get("1.0", "end").strip() == ctl.plain_summary(app.result)
    assert not app.summary_panel.winfo_manager()                  # the plain text is folded away until asked for
    app.summary_button.invoke()
    assert app.summary_panel.winfo_manager()


def test_the_preprocessing_check_gets_its_own_panel(answered):
    app = answered
    assert not app.sensitivity_panel.winfo_manager()
    app.sensitivity_button.invoke()
    wait(app)
    assert app.errors == []
    assert app.sensitivity_panel.winfo_manager()
    assert "leaky preprocessing" in app.sensitivity_text.get()
    assert "Preprocessing check" in app.summary.get("1.0", "end")


def test_starting_another_audit_asks_first_then_clears_the_window(answered, monkeypatch):
    app = answered
    monkeypatch.setattr("leakdeflator.gui.app.messagebox.askokcancel", lambda *a, **k: False)
    app.restart_button.invoke()                     # "Cancel": the result on screen is not thrown away by a slip
    assert app.step == "results" and app.result is not None

    monkeypatch.setattr("leakdeflator.gui.app.messagebox.askokcancel", lambda *a, **k: True)
    app.restart_button.invoke()
    assert app.step == "inputs" and app.reachable == {"inputs"}
    assert app.audit is None and app.result is None
    assert app.data_path.get() == "" and app.target.get() == "" and app.group_col.get() == ctl.NONE
    assert app.header.states == {"inputs": "current", "findings": "locked", "results": "locked"}
    assert str(app.export_button.cget("state")) == "disabled"
    assert all(not mark.done for mark in app.marks)


def test_the_window_draws_its_bars_itself():
    """The answer page needs no chart library: the bars are drawn on a Tk canvas."""
    from pathlib import Path

    import leakdeflator.gui.app as window

    assert "matplotlib" not in Path(window.__file__).read_text(encoding="utf-8")
