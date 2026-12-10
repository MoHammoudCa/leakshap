"""Temporary diagnosis of the macOS window hang (WP10b): which events and Python callbacks keep Tk busy.

Opens the window without sv-ttk (the case that hangs in CI on macOS) and with it (the case that works),
withdrawn as in the tests, and handles events one at a time for at most 20 seconds, counting the Python
functions that run. A stuck run prints Python's stack after 90 seconds. To be removed once the cause is fixed.
"""
import collections
import faulthandler
import sys
import time

import _tkinter

faulthandler.dump_traceback_later(90, exit=True)


def bare_binding() -> None:
    """What a fresh Tk binds on its main window's class for theme changes (the suspected loop)."""
    import tkinter

    root = tkinter.Tk()
    root.withdraw()
    print("binding of <<ThemeChanged>> on", root.winfo_class(), "before LeakDeflator's theme:",
          repr(root.bind_class(root.winfo_class(), "<<ThemeChanged>>")), flush=True)
    root.destroy()


def run(without_theme: bool) -> None:
    saved = sys.modules.get("sv_ttk")
    if without_theme:
        sys.modules["sv_ttk"] = None
    from leakdeflator.gui.app import App

    window = App()
    window.withdraw()
    print(f"\n== {'without' if without_theme else 'with'} sv-ttk: look {window.look}, theme "
          f"{window.tk.call('ttk::style', 'theme', 'use')}, screen {window.winfo_screenwidth()}x"
          f"{window.winfo_screenheight()}, Tk {window.tk.call('info', 'patchlevel')}", flush=True)
    calls = collections.Counter()

    def profile(frame, event, arg):
        if event == "call":
            name = frame.f_code.co_filename.replace("\\", "/").split("/")[-1]
            if name in ("app.py", "widgets.py", "theme.py", "__init__.py"):
                calls[f"{name}:{frame.f_code.co_name}"] += 1

    sys.setprofile(profile)
    start, handled = time.time(), 0
    while time.time() - start < 20:
        if not window.tk.dooneevent(_tkinter.ALL_EVENTS | _tkinter.DONT_WAIT):
            break
        handled += 1
    sys.setprofile(None)
    busy = time.time() - start >= 20
    print(f"events handled: {handled} in {time.time() - start:.1f} s; still busy after 20 s: {busy}", flush=True)
    for name, count in calls.most_common(20):
        print(f"  {count:8d}  {name}")
    pending = window.tk.call("after", "info")
    print("  pending after:", pending, flush=True)
    for job in (pending if isinstance(pending, tuple) else [pending]):
        if job:
            window.after_cancel(job)
    window.destroy()
    if without_theme:
        if saved is None:
            sys.modules.pop("sv_ttk", None)
        else:
            sys.modules["sv_ttk"] = saved


bare_binding()
run(without_theme=False)
run(without_theme=True)
faulthandler.cancel_dump_traceback_later()
