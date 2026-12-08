"""The three steps of the window: set up, what we find, the answer.

A side bar shows where the user is. A finished step has a tick and can be gone back to; a step whose content
does not exist yet is locked. Under each step a short note says what it holds.
"""
import pytest

from gui_support import import_tkinter

import_tkinter(module_level=True)

from test_gui_app import app, wait  # noqa: E402,F401  (the window fixture and its waiting helper)
from test_gui_controller import _write_case  # noqa: E402

from leakdeflator.gui.widgets import STEPS, step_states  # noqa: E402


def test_the_steps_are_the_three_parts_of_an_audit():
    assert [name for name, _ in STEPS] == ["inputs", "findings", "results"]
    assert [title for _, title in STEPS] == ["Set up", "What we find", "The answer"]


@pytest.mark.parametrize("current, reachable, expected", [
    ("inputs", {"inputs"}, {"inputs": "current", "findings": "locked", "results": "locked"}),
    ("findings", {"inputs", "findings"}, {"inputs": "done", "findings": "current", "results": "locked"}),
    ("results", {"inputs", "findings", "results"}, {"inputs": "done", "findings": "done", "results": "current"}),
    # back on an earlier step: the later ones stay reachable but are not ticked as "before here"
    ("inputs", {"inputs", "findings", "results"}, {"inputs": "current", "findings": "open", "results": "open"}),
    ("findings", {"inputs", "findings", "results"}, {"inputs": "done", "findings": "current", "results": "open"}),
])
def test_each_step_is_current_done_open_or_locked(current, reachable, expected):
    assert step_states(current, reachable) == expected


def test_a_new_window_shows_the_set_up_and_locks_the_rest(app):
    assert app.step == "inputs"
    assert app.header.states == {"inputs": "current", "findings": "locked", "results": "locked"}
    app.show_step("findings")                        # nothing to show yet
    assert app.step == "inputs"
    app.header.click("results")
    assert app.step == "inputs"


def test_the_side_bar_follows_the_audit_and_lets_the_user_go_back(app, tmp_path):
    app.data_path.set(str(_write_case(tmp_path)))
    app._load_columns()
    wait(app)
    app.target.set("y")
    app.group_col.set("pid")
    app.n_boot.set("50")
    app.n_repeats.set("0")
    app._detect()
    wait(app)
    assert app.errors == []
    assert app.step == "findings"
    assert app.header.states == {"inputs": "done", "findings": "current", "results": "locked"}
    assert app.header.notes["inputs"] == "1 file"            # the data file; its split is one of its columns

    app.header.click("inputs")                       # a click on a finished step goes there
    assert app.step == "inputs"
    assert app.header.states == {"inputs": "current", "findings": "open", "results": "locked"}
    app.header.click("findings")
    assert app.step == "findings"

    app._quantify()
    wait(app)
    assert app.errors == []
    assert app.step == "results"
    assert app.header.states == {"inputs": "done", "findings": "done", "results": "current"}
    found = sum(1 for finding in app.audit.findings.values() if finding.detected)
    assert app.header.notes["findings"] == f"{found} leak{'' if found == 1 else 's'}"

    app.show_step("inputs")                          # detecting again makes the old result unreachable
    app._detect()
    wait(app)
    assert app.step == "findings"
    assert app.header.states["results"] == "locked"


def test_only_the_shown_step_is_on_screen(app):
    app.deiconify()
    app.update()
    assert app.pages["inputs"].winfo_ismapped()
    assert not app.pages["findings"].winfo_ismapped() and not app.pages["results"].winfo_ismapped()
