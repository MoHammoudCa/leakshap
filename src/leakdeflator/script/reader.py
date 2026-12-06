"""Turn a script or a notebook into one piece of Python code, remembering where each line came from."""
from __future__ import annotations

import ast
import json
from dataclasses import dataclass, field
from pathlib import Path

from leakdeflator.core.errors import InputError


@dataclass
class Source:
    """The code to read. `cells` maps a line of `text` to (cell number, line in that cell) for notebooks."""

    text: str
    name: str = "script"
    cells: dict[int, tuple[int, int]] = field(default_factory=dict)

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


def magic(line: str) -> bool:
    """Notebook commands such as %matplotlib inline or !pip install are not Python."""
    return line.lstrip().startswith(("%", "!"))


def from_notebook(path: Path) -> Source:
    try:
        notebook = json.loads(path.read_text(encoding="utf-8"))
        cells = notebook["cells"]
    except (ValueError, KeyError, TypeError):
        raise InputError(f"{path.name} is not a Jupyter notebook that can be read.") from None
    lines, places = [], {}
    number = 0
    for cell in cells:
        if cell.get("cell_type") != "code":
            continue
        number += 1
        source = cell.get("source", "")
        text = "".join(source) if isinstance(source, list) else str(source)
        for inner, line in enumerate(text.splitlines(), start=1):
            # a magic line becomes `pass` with its indent kept, so the lines around it still parse
            lines.append(line[:len(line) - len(line.lstrip())] + "pass" if magic(line) else line)
            places[len(lines)] = (number, inner)
    return Source("\n".join(lines) + "\n", path.name, places)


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
