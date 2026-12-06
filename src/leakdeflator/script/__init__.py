"""Read a script or a notebook for leaks that only the code shows.

    from leakdeflator.script import check
    for finding in check("train.py"):
        print(finding.line, finding.title, finding.message)

Nothing is run and nothing leaves the computer: the code is parsed with Python's own `ast` module.
"""
from .reader import Source, read
from .rules import LEAKS, TITLES, ScriptFinding, apply
from .flow import Flow

__all__ = ["LEAKS", "TITLES", "ScriptFinding", "Source", "check", "check_text", "read"]


def check_source(source: Source, strict: bool = False) -> list[ScriptFinding]:
    return apply(Flow(source.tree(), strict=strict).run())


def check(path) -> list[ScriptFinding]:
    """The leaks found in a .py file or a .ipynb notebook."""
    return check_source(read(path))


def check_text(text: str, strict: bool = False) -> list[ScriptFinding]:
    """The leaks found in code given as text."""
    return check_source(Source(text), strict=strict)
