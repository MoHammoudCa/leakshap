import importlib.util
import sys

TK_HELP = {
    "linux": "sudo apt install python3-tk  (or your distribution's Tk package)",
    "darwin": "use the Python installer from python.org, or: brew install python-tk",
    "win32": "reinstall Python from python.org and tick 'tcl/tk and IDLE'",
}


def missing_parts() -> tuple[bool, bool]:
    """Whether Tk and matplotlib can be imported."""
    has_tk = importlib.util.find_spec("_tkinter") is not None
    has_matplotlib = importlib.util.find_spec("matplotlib") is not None
    return has_tk, has_matplotlib


def has_theme() -> bool:
    """Whether the theme library of the window (sv-ttk) is installed."""
    return importlib.util.find_spec("sv_ttk") is not None


def main() -> int:
    has_tk, has_matplotlib = missing_parts()
    if not has_tk:
        hint = TK_HELP.get(sys.platform, "install the Tk package for your Python")
        print("The LeakDeflator window needs Tk, which this Python does not have.", file=sys.stderr)
        print(f"To add it: {hint}", file=sys.stderr)
        print("Everything else works without it, for example: leakdeflator data.csv --split split.csv --target y",
              file=sys.stderr)
        return 1
    if not has_matplotlib:
        print('The results chart needs matplotlib: pip install "leakdeflator[gui]". The window opens without it.',
              file=sys.stderr)
    if not has_theme():
        print('The modern look needs sv-ttk: pip install "leakdeflator[gui]". The window opens without it, '
              "in a plainer look.", file=sys.stderr)
    from leakdeflator.gui.app import run

    run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
