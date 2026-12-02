"""GUI tests skip where Tkinter or a display is missing, but fail where they are required."""
import sys

import pytest

from gui_support import gui_unavailable, import_tkinter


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
