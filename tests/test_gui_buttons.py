"""Nothing in the window is a link: whatever can be clicked is a button."""
from gui_support import import_tkinter

import_tkinter(module_level=True)

from tkinter import font as tkfont  # noqa: E402

from test_gui_app import app, wait  # noqa: E402,F401
from test_gui_controller import _write_case  # noqa: E402
from test_gui_findings import detect  # noqa: E402
from test_gui_results import answered  # noqa: E402,F401

from leakdeflator.gui import widgets  # noqa: E402
from leakdeflator.gui.widgets import PillButton  # noqa: E402


def everything_in(widget):
    yield widget
    for child in widget.winfo_children():
        yield from everything_in(child)


def underlined(widget) -> bool:
    try:
        return bool(tkfont.Font(root=widget, font=widget.cget("font")).actual("underline"))
    except Exception:                      # a widget without a font option
        return False


def test_the_advanced_options_open_from_a_button(app):
    button = app.advanced_button
    assert isinstance(button, PillButton) and button.cget("kind") == "toggle"
    assert button.cget("text") == "Advanced options" and not button.cget("selected")
    button.invoke()
    assert app.advanced_open and button.cget("selected")           # it stays filled while the options show
    button.invoke()
    assert not app.advanced_open and not button.cget("selected")


def test_the_group_suggestion_is_a_button(app):
    assert isinstance(app.suggest_button, PillButton)
    assert app.suggest_button.cget("text") == "Suggest it for me"


def test_what_each_check_said_opens_from_a_button(app, tmp_path):
    detect(app, _write_case(tmp_path), group="pid")
    button = app.details_button
    assert isinstance(button, PillButton) and button.cget("kind") == "toggle"
    button.invoke()
    assert app.check_details.winfo_manager() and button.cget("selected")
    button.invoke()
    assert not app.check_details.winfo_manager() and not button.cget("selected")


def test_the_answer_page_has_buttons_for_the_summary_and_for_starting_again(answered):
    app = answered
    assert isinstance(app.restart_button, PillButton) and app.restart_button.cget("text") == "Start another audit"
    button = app.summary_button
    assert isinstance(button, PillButton) and button.cget("kind") == "toggle"
    assert button.cget("text") == "Show the summary as plain text"
    button.invoke()
    assert button.cget("text") == "Hide the plain-text summary" and button.cget("selected")
    button.invoke()
    assert button.cget("text") == "Show the summary as plain text" and not button.cget("selected")


def test_no_text_in_the_window_is_underlined(answered):
    assert not hasattr(widgets, "Link")
    assert [w for w in everything_in(answered) if underlined(w)] == []
