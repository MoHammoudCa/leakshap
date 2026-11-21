"""`python -m leakshap` starts the GUI."""

from __future__ import annotations


def main() -> None:
    try:
        from leakshap.gui.app import run  # type: ignore[import-not-found]
    except ImportError:
        print("The leakshap GUI is not built yet (planned for week 3).")
        return
    run()


if __name__ == "__main__":
    main()
