"""GUI tests skip where Tkinter or a display is missing, but fail where they are required."""
import sys

import pytest

from gui_support import gui_unavailable, import_tkinter, start_window


def test_gui_tests_skip_when_not_required(monkeypatch):
    monkeypatch.delenv("REQUIRE_GUI_TESTS", raising=False)
    with pytest.raises(pytest.skip.Exception, match="No display"):
        gui_unavailable("No display")


def test_gui_tests_fail_when_required(monkeypatch):
    monkeypatch.setenv("REQUIRE_GUI_TESTS", "1")
    with pytest.raises(pytest.fail.Exception, match="REQUIRE_GUI_TESTS=1.*No display"):
        gui_unavailable("No display")


def test_missing_tkinter_fails_when_required(monkeypatch):
    monkeypatch.setenv("REQUIRE_GUI_TESTS", "1")
    monkeypatch.setitem(sys.modules, "tkinter", None)          # makes "import tkinter" fail
    with pytest.raises(pytest.fail.Exception, match="Tkinter"):
        import_tkinter()


def test_missing_tkinter_skips_when_not_required(monkeypatch):
    monkeypatch.delenv("REQUIRE_GUI_TESTS", raising=False)
    monkeypatch.setitem(sys.modules, "tkinter", None)
    with pytest.raises(pytest.skip.Exception, match="Tkinter"):
        import_tkinter()


class FlakyTk:
    """Fails to start `failures` times, like Tk on some Windows CI machines, then starts."""

    def __init__(self, failures):
        self.failures, self.calls = failures, 0

    def __call__(self):
        tkinter = import_tkinter()
        self.calls += 1
        if self.calls <= self.failures:
            raise tkinter.TclError("Can't find a usable init.tcl")
        return "window"


def test_window_start_is_retried_after_a_failed_start():
    factory = FlakyTk(failures=2)
    assert start_window(factory, attempts=3, pause=0) == "window"
    assert factory.calls == 3


def test_window_that_never_starts_still_fails_when_required(monkeypatch):
    monkeypatch.setenv("REQUIRE_GUI_TESTS", "1")
    factory = FlakyTk(failures=10)
    with pytest.raises(pytest.fail.Exception, match="after 3 attempts.*init.tcl"):
        start_window(factory, attempts=3, pause=0)
    assert factory.calls == 3
