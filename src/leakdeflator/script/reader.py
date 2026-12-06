"""Turn a script or a notebook into one piece of Python code, remembering where each line came from."""
from __future__ import annotations

import ast
import json
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

from leakdeflator.core.errors import InputError


@dataclass
class Source:
    """The code to read. `cells` maps a line of `text` to (cell number, line in that cell) for notebooks."""

    text: str
    name: str = "script"
    cells: dict[int, tuple[int, int]] = field(default_factory=dict)
    skipped: list[int] = field(default_factory=list)     # notebook cells that are not valid Python

    def tree(self) -> ast.Module:
        try:
            return ast.parse(self.text)
        except SyntaxError as error:
            where = self.where(error.lineno or 0)
            raise InputError(f"{self.name} is not valid Python ({where}: {error.msg}).") from None

    def where(self, line: int) -> str:
        if line in self.cells:
            cell, inner = self.cells[line]
            return f"cell {cell}, line {inner}"
        return f"line {line}"


PYTHON_CELLS = ("time", "timeit", "capture", "python", "python3", "prun", "debug")     # cell magics around Python


def magic(line: str) -> bool:
    """Notebook commands such as %matplotlib inline or !pip install are not Python."""
    return line.lstrip().startswith(("%", "!"))


def from_notebook(path: Path) -> Source:
    try:
        notebook = json.loads(path.read_text(encoding="utf-8"))
        cells = notebook["cells"]
    except (ValueError, KeyError, TypeError):
        raise InputError(f"{path.name} is not a Jupyter notebook that can be read.") from None
    lines, places, skipped = [], {}, []
    number = 0
    for cell in cells:
        if cell.get("cell_type") != "code":
            continue
        number += 1
        source = cell.get("source", "")
        text = "".join(source) if isinstance(source, list) else str(source)
        # a magic line becomes `pass` with its indent kept, so the lines around it still parse
        own = [line[:len(line) - len(line.lstrip())] + "pass" if magic(line) else line for line in text.splitlines()]
        own = None if other_language(text) else readable(own)
        if own is None:             # shell commands, another language, half-written code: read around it
            skipped.append(number)
            own = [""] * len(text.splitlines())
        for inner, line in enumerate(own, start=1):
            lines.append(line)
            places[len(lines)] = (number, inner)
    if number and len(skipped) == number:
        raise InputError(f"No code cell of {path.name} is valid Python.")
    return Source("\n".join(lines) + "\n", path.name, places, skipped)


def other_language(text: str) -> bool:
    """%%bash, %%sql, %%R and the like: the whole cell is not Python, even where it happens to parse."""
    first = next((line.strip() for line in text.splitlines() if line.strip()), "")
    return first.startswith("%%") and first[2:].split()[:1] not in ([name] for name in PYTHON_CELLS)


def readable(lines: list[str]) -> list[str] | None:
    """The lines of a cell if they parse, also after taking a pasted indent away; None if they do not."""
    for attempt in ("\n".join(lines), textwrap.dedent("\n".join(lines))):
        try:
            ast.parse(attempt)
        except (SyntaxError, ValueError):
            continue
        return attempt.split("\n") if lines else []
    return None


def read(path) -> Source:
    """Read a .py file or a .ipynb notebook."""
    path = Path(path)
    if not path.is_file():
        raise InputError(f"The script {path} was not found.")
    if path.suffix.lower() == ".ipynb":
        return from_notebook(path)
    try:
        return Source(path.read_text(encoding="utf-8"), path.name)
    except UnicodeDecodeError:
        raise InputError(f"{path.name} is not a text file.") from None
