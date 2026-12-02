"""Skip GUI tests where Tkinter or a display is missing, unless they are required.

Set REQUIRE_GUI_TESTS=1 where the GUI must be tested (CI, the authors' test
environments): a missing Tkinter or display then fails the test instead of
skipping it, so a broken GUI setup cannot pass unnoticed.
"""
import os
import time

import pytest


def gui_required() -> bool:
    return os.environ.get("REQUIRE_GUI_TESTS") == "1"


def gui_unavailable(reason: str, module_level: bool = False):
    """Skip with `reason`, or fail when GUI tests are required."""
    if gui_required():
        pytest.fail(f"GUI tests are required here (REQUIRE_GUI_TESTS=1) but cannot run: {reason}",
                    pytrace=False)
    pytest.skip(reason, allow_module_level=module_level)


def start_window(factory, attempts: int = 3, pause: float = 1.0):
    """Create a Tk window with `factory`, retrying a failed start.

    GitHub's hosted Windows machines sometimes fail to read Tcl's own init.tcl
    ("couldn't read file ... init.tcl: No error") although the next start works. A
    window that still cannot start after `attempts` tries skips the test, or fails
    it when GUI tests are required.
    """
    tkinter = import_tkinter()
    for attempt in range(1, attempts + 1):
        try:
            return factory()
        except tkinter.TclError as exc:
            error = exc
            if attempt < attempts:
                time.sleep(pause)
    gui_unavailable(f"Tk could not start after {attempts} attempts: {error}")


def import_tkinter(module_level: bool = False):
    """Return the tkinter module, or skip (or fail, when required) if it is missing."""
    try:
        import tkinter
    except ImportError as exc:
        gui_unavailable(f"Tkinter is not installed: {exc}", module_level=module_level)
    return tkinter
