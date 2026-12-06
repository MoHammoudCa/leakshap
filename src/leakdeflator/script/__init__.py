"""Read a script or a notebook for leaks that only the code shows.

    from leakdeflator.script import check
    for finding in check("train.py"):
        print(finding.line, finding.title, finding.message)

Nothing is run and nothing leaves the computer: the code is parsed with Python's own `ast` module.
"""
from .flow import Flow
from .link import Linked, link, only_in_the_data
from .reader import Source, read
from .rules import LEAKS, TITLES, ScriptFinding, apply

__all__ = ["LEAKS", "TITLES", "Linked", "ScriptFinding", "Source", "check", "check_text", "link", "only_in_the_data",
           "read"]


def check_source(source: Source, columns=None, target: str | None = None, strict: bool = False) -> list[ScriptFinding]:
    flow = Flow(source.tree(), strict=strict, columns=columns, target=target)
    flow.run()
    return apply(flow)


def check(path, columns=None, target: str | None = None) -> list[ScriptFinding]:
    """The leaks found in a .py file or a .ipynb notebook.

    `columns` and `target` are the column names of the data file and its target, when they are known:
    with them, an identifier or the target left among the features can be seen.
    """
    return check_source(read(path), columns, target)


def check_text(text: str, columns=None, target: str | None = None, strict: bool = False) -> list[ScriptFinding]:
    """The leaks found in code given as text."""
    return check_source(Source(text), columns, target, strict)
