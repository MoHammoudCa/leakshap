"""Take the screenshots of the desktop interface used in the user guide and the paper.

    python docs/make_screenshots.py            # needs a display (on Linux without one: xvfb-run -a python ...)

It drives the real window on the Parkinson's example (examples/parkinsons) exactly as a user would: choose the
data file and the split file, pick the target and the patient column, detect, tick the flagged proxy, quantify.
The pictures are written to docs/images/. Screenshots depend on the platform's look; the guide says which
platform they come from.
"""
from __future__ import annotations

import argparse
import os
import platform
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "parkinsons"
OUT = ROOT / "docs" / "images"
SIZE = (1180, 800)


def wait(window, timeout=900):
    end = time.time() + timeout
    while time.time() < end:
        window.update()
        if not window.busy:
            window.update()
            return
        time.sleep(0.05)
    raise TimeoutError("The background task did not finish.")


def settle(window, seconds=0.6):
    end = time.time() + seconds
    while time.time() < end:
        window.update()
        time.sleep(0.05)


def grab(window, path: Path) -> Path:
    """Save the window as a PNG: Pillow where it can read the screen, ImageMagick's `import` otherwise."""
    settle(window)
    x, y = window.winfo_rootx(), window.winfo_rooty()
    w, h = window.winfo_width(), window.winfo_height()
    try:
        from PIL import ImageGrab

        ImageGrab.grab(bbox=(x, y, x + w, y + h), xdisplay=os.environ.get("DISPLAY")).save(path)
    except Exception:
        subprocess.run(["import", "-window", "root", "-crop", f"{w}x{h}+{x}+{y}", str(path)], check=True)
    return path


def main(argv=None) -> list[Path]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    from leakdeflator.gui.app import App

    os.chdir(EXAMPLE)                    # the file boxes then show plain file names, as after browsing
    app = App()
    app.geometry(f"{SIZE[0]}x{SIZE[1]}+0+0")
    app.errors = []
    app._error = app.errors.append
    written = []

    app.data_path.set("parkinsons_updrs.data")
    app._load_columns()
    wait(app)
    app.split_mode.set("file")
    app._split_mode_changed()
    app.split_file.set("random_split.csv")
    app.target.set("motor_UPDRS")
    app.group_col.set("subject#")
    app._update_hint()
    written.append(grab(app, args.out / "gui_inputs_own_work.png"))

    # The reviewer's view of the same files: a published score to check, before anything is run.
    app.review_mode.set("review")
    app._review_changed()
    app.reported_text.set("0.996")
    app.reported_metric.set("r2")
    written.append(grab(app, args.out / "gui_inputs_review.png"))
    app.review_mode.set("own")
    app._review_changed()
    app.reported_text.set("")

    app._detect()
    wait(app)
    for name, var in app.proxy_vars.items():
        if name == "total_UPDRS":       # the user confirms the flagged proxy, as in the example's README
            var.set(True)
    app._update_fixes()
    written.append(grab(app, args.out / "gui_findings.png"))

    app._quantify()
    wait(app)
    written.append(grab(app, args.out / "gui_results.png"))

    if app.errors:
        raise SystemExit("The window reported errors: " + "; ".join(app.errors))
    app.destroy()
    note = args.out / "SCREENSHOTS.md"
    import tkinter

    note.write_text(f"Screenshots taken by docs/make_screenshots.py on {platform.system()} "
                    f"(Python {platform.python_version()}, Tk {tkinter.TkVersion}) with the Parkinson's example.\n",
                    encoding="utf-8")
    for path in written:
        print(path)
    return written


if __name__ == "__main__":
    main()
