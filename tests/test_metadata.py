"""The documentation a user reads is real and its links work (WP6, step 6.1).

The user guide is the main help for people with no technical background, so a placeholder or a broken link
there is a real defect. The package metadata (authors in `pyproject.toml` and `CITATION.cff`) joins this check
when the authors' details are added (WP6b).
"""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Text that marks an unfinished document.
PLACEHOLDERS = ("placeholder", "your name", "your.email", "your given name", "your family name", "todo", "tbd")

# Every Markdown file a user may open: the README, the user guide and the examples.
USER_DOCS = ["README.md", "docs/README.md", "examples/README.md"]

LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")


def user_markdown():
    files = [ROOT / name for name in USER_DOCS]
    files += sorted((ROOT / "docs").rglob("*.md")) + sorted((ROOT / "examples").rglob("*.md"))
    return sorted(set(files))


def relative_links(path: Path):
    for target in LINK.findall(path.read_text(encoding="utf-8")):
        if re.match(r"^[a-z][a-z0-9+.-]*:", target, re.IGNORECASE) or target.startswith("#"):
            continue                                   # web addresses and links inside the same page
        yield target.split("#", 1)[0]


@pytest.mark.parametrize("name", USER_DOCS)
def test_user_documents_exist_and_have_content(name):
    path = ROOT / name
    assert path.is_file(), f"{name} is missing"
    words = len(path.read_text(encoding="utf-8").split())
    assert words >= 150, f"{name} has only {words} words; it should be a real document"


def test_no_placeholder_text_in_the_user_documents():
    found = []
    for path in user_markdown():
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            lowered = line.lower()
            found += [f"{path.relative_to(ROOT)}:{number}: {word!r}" for word in PLACEHOLDERS
                      if re.search(rf"\b{re.escape(word)}\b", lowered)]
    assert not found, "placeholder text left:\n" + "\n".join(found)


def test_every_relative_link_in_the_user_documents_resolves():
    broken = []
    for path in user_markdown():
        for target in relative_links(path):
            if target and not (path.parent / target).exists():
                broken.append(f"{path.relative_to(ROOT)} -> {target}")
    assert not broken, "broken links:\n" + "\n".join(broken)


def test_the_user_guide_explains_the_desktop_interface_first():
    """The guide is for people who never use a terminal: the desktop interface comes before any command."""
    text = (ROOT / "docs" / "README.md").read_text(encoding="utf-8")
    gui = text.lower().find("leakdeflator-gui")
    command = text.find("```")
    assert gui != -1, "the guide must say how to open the desktop interface"
    assert "Look for leaks" in text and "I am reviewing someone else's result" in text     # the window's own words
    images = [t for t in relative_links(ROOT / "docs" / "README.md") if t.lower().endswith((".png", ".svg"))]
    assert images, "the guide should show the interface with screenshots"
    assert command == -1 or gui < command or text.lower().find("desktop") < command
