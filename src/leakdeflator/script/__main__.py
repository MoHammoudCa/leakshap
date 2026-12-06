"""Check a script on its own:  python -m leakdeflator.script train.py"""
from __future__ import annotations

import sys

from leakdeflator.core.errors import LeakDeflatorError

from . import check, read


def main(argv=None) -> int:
    paths = sys.argv[1:] if argv is None else argv
    if len(paths) != 1 or paths[0] in ("-h", "--help"):
        print("Usage: python -m leakdeflator.script <script.py or notebook.ipynb>")
        return 2
    try:
        source = read(paths[0])
        findings = check(paths[0])
    except LeakDeflatorError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    if source.skipped:
        cells = ", ".join(str(cell) for cell in source.skipped)
        print(f"Not valid Python, skipped: cell {cells}." if len(source.skipped) == 1
              else f"Not valid Python, skipped: cells {cells}.")
    if not findings:
        print(f"{source.name}: no leak found in the code.")
        return 0
    for found in findings:
        mark = "!" if found.level == "found" else "?"
        print(f" {mark} {source.where(found.line)}: {found.title}\n     {found.message}\n     Fix: {found.fix}")
    return 1 if any(found.level == "found" for found in findings) else 0


if __name__ == "__main__":
    raise SystemExit(main())
