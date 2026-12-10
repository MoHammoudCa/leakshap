"""Temporary diagnosis of the macOS window hang (WP10b): which part of the plain look starts Tk's event storm.

The window without sv-ttk keeps Tk busy forever on macOS (Tk 8.6) while our own code only runs its timer; with
sv-ttk it is quiet. Here the plain look is built up piece by piece, and for each version the window is opened
withdrawn, as in the tests, and Tk's events are handled for at most 5 seconds. The first version that stays
busy names the cause. A stuck run prints Python's stack after 150 seconds. To be removed once fixed.
"""
import faulthandler
import sys
import time

import _tkinter

faulthandler.dump_traceback_later(200, exit=True)
sys.modules["sv_ttk"] = None                      # the plain look

from tkinter import ttk  # noqa: E402

from leakdeflator.gui import theme  # noqa: E402
from leakdeflator.gui.app import App  # noqa: E402

FULL = theme._plain
SHARED = theme._our_styles


def no_shared(style):
    pass                                           # skip the styles both looks share


def shared_without_palette(style):
    root = style.master
    real = root.tk_setPalette
    root.tk_setPalette = lambda *a, **k: None
    try:
        SHARED(style)
    finally:
        root.tk_setPalette = real


def clam(style):
    style.theme_use("clam")


def root_options(style):
    clam(style)
    style.configure(".", foreground=theme.INK, font="LDBody", bordercolor=theme.LINE, lightcolor=theme.PANEL,
                    darkcolor=theme.PANEL, troughcolor=theme.TRACK, focuscolor=theme.ACCENT)


def boxes(style):
    clam(style)
    for name in ("TEntry", "TCombobox", "TSpinbox"):
        style.configure(name, fieldbackground=theme.PANEL, padding=7)
    style.map("TCombobox", fieldbackground=[("readonly", theme.PANEL), ("disabled", "#eef1f2")])


def buttons(style):
    clam(style)
    style.configure("TButton", background=theme.PANEL, padding=(12, 7))
    style.map("TButton", background=[("active", "#eef2f3"), ("disabled", "#eef1f2")],
              foreground=[("disabled", theme.LOCKED)])


def trees(style):
    clam(style)
    style.configure("Treeview", fieldbackground=theme.PANEL, background=theme.PANEL)
    style.configure("Treeview.Heading", font="LDStrong", background="#eef1f2")


def system_theme(style):
    pass                                           # keep the system's theme, configure nothing


def full_then_idle(style):
    FULL(style)
    style.master.update_idletasks()


VERSIONS = [("system theme, no shared styles", system_theme, no_shared),
            ("system theme, shared without tk_setPalette", system_theme, shared_without_palette),
            ("system theme, nothing configured", system_theme, SHARED), ("clam only", clam, SHARED),
            ("clam + root options", root_options, SHARED), ("clam + entry boxes", boxes, SHARED),
            ("clam + buttons", buttons, SHARED), ("clam + tree views", trees, SHARED),
            ("full plain look", FULL, SHARED), ("full plain look + update_idletasks", full_then_idle, SHARED),
            ("full plain look, shared without tk_setPalette", FULL, shared_without_palette)]


def busy(plain, shared) -> str:
    theme._plain, theme._our_styles = plain, shared
    window = App()
    window.withdraw()
    start, handled = time.time(), 0
    while time.time() - start < 5:
        if not window.tk.dooneevent(_tkinter.ALL_EVENTS | _tkinter.DONT_WAIT):
            break
        handled += 1
    stuck = time.time() - start >= 5
    pending = window.tk.call("after", "info")
    for job in (pending if isinstance(pending, tuple) else [pending]):
        if job:
            window.after_cancel(job)
    window.destroy()
    return f"{'BUSY' if stuck else 'quiet'}  ({handled} events)"


print("Tk", __import__("tkinter").Tcl().eval("info patchlevel"), flush=True)
for name, plain, shared in VERSIONS:
    print(f"{name:48s} {busy(plain, shared)}", flush=True)
theme._plain, theme._our_styles = FULL, SHARED
faulthandler.cancel_dump_traceback_later()
