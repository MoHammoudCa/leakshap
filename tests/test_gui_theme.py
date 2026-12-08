"""The window's look.

With sv-ttk installed the window uses the Sun Valley theme. Without it the window must still open, in a
built-in theme with the same style names, so the layout code never has to ask which one is in use.
"""
import sys
from pathlib import Path

import pytest

from gui_support import import_tkinter, start_window

tkinter = import_tkinter(module_level=True)

from tkinter import font as tkfont  # noqa: E402
from tkinter import ttk  # noqa: E402

from leakdeflator.gui import theme  # noqa: E402

OUR_STYLES = ("Card.TFrame", "Accent.TButton", "Toggle.TButton", "Head.TLabel", "Title.TLabel", "Field.TLabel",
              "Hint.TLabel", "Found.TLabel", "Clean.TLabel")


@pytest.fixture
def root():
    window = start_window(tkinter.Tk)
    window.withdraw()
    yield window
    window.destroy()


@pytest.fixture
def no_sun_valley(monkeypatch):
    monkeypatch.setitem(sys.modules, "sv_ttk", None)      # importing it now raises ImportError


def test_the_sun_valley_theme_is_used_when_it_is_installed(root):
    pytest.importorskip("sv_ttk")
    assert theme.apply(root) == "sun-valley"
    assert ttk.Style(root).theme_use() == "sun-valley-light"


def test_without_it_the_window_falls_back_to_a_built_in_theme(root, no_sun_valley):
    assert not theme.has_sun_valley()
    assert theme.apply(root) == "plain"
    assert ttk.Style(root).theme_use() in ttk.Style(root).theme_names()


@pytest.mark.parametrize("with_library", [True, False])
def test_every_style_the_layout_uses_exists_in_both_looks(root, monkeypatch, with_library):
    if with_library:
        pytest.importorskip("sv_ttk")
    else:
        monkeypatch.setitem(sys.modules, "sv_ttk", None)
    theme.apply(root)
    style = ttk.Style(root)
    for name in OUR_STYLES:
        widget = {"TFrame": ttk.Frame, "TButton": ttk.Button, "TLabel": ttk.Label}[name.split(".")[-1]]
        widget(root, style=name)                          # an unknown layout raises TclError
    assert style.lookup("Hint.TLabel", "foreground") == theme.HINT
    assert style.lookup("Found.TLabel", "foreground") == theme.FOUND_TEXT
    assert style.lookup("Found.TLabel", "background") == theme.FOUND_FILL


def test_the_text_uses_a_font_this_computer_has(root):
    """The theme asks for 'Segoe UI Variable'. Where it is missing, Tk falls back to an ugly default."""
    pytest.importorskip("sv_ttk")
    theme.apply(root)
    families = set(tkfont.families(root))
    family = theme.font_family(root)
    assert family in families
    for name in ("SunValleyBodyFont", "SunValleyBodyStrongFont", "SunValleyCaptionFont", "SunValleySubtitleFont"):
        assert tkfont.nametofont(name, root=root).actual("family") == tkfont.Font(root=root, family=family).actual("family")


def test_the_first_font_of_the_list_that_exists_wins():
    assert theme.pick_family(["Missing One", "Helvetica", "Arial"], {"Arial", "Helvetica"}) == "Helvetica"
    assert theme.pick_family(["Missing One"], {"Arial"}) is None
    # Tk does not care about the case of a family name, and Linux lists them in lower case
    assert theme.pick_family(["DejaVu Sans", "Helvetica"], {"helvetica", "fixed"}) == "helvetica"


def test_the_window_opens_and_works_without_the_theme_library(no_sun_valley):
    from leakdeflator.gui.app import App

    window = start_window(App)
    try:
        window.withdraw()
        window.update()
        assert window.look == "plain"
        assert window.detect_button.winfo_exists()
    finally:
        window.destroy()


def test_the_window_says_which_look_it_has():
    pytest.importorskip("sv_ttk")
    from leakdeflator.gui.app import App

    window = start_window(App)
    try:
        window.withdraw()
        assert window.look == "sun-valley"
    finally:
        window.destroy()


def test_the_theme_library_is_installed_with_the_window():
    text = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    gui = next(line for line in text.splitlines() if line.startswith("gui = "))
    assert '"sv-ttk>=2.6"' in gui and '"matplotlib>=3.7"' in gui


# ---- the clean look: a dark title bar, a white page without boxes, a quiet status strip

@pytest.mark.parametrize("with_library", [True, False])
def test_the_page_is_white_and_the_bars_have_their_own_colours(root, monkeypatch, with_library):
    if with_library:
        pytest.importorskip("sv_ttk")
    else:
        monkeypatch.setitem(sys.modules, "sv_ttk", None)
    theme.apply(root)
    style = ttk.Style(root)
    assert theme.BACKGROUND == "#ffffff"
    assert style.lookup("TFrame", "background") == theme.BACKGROUND
    assert style.lookup("TLabel", "background") == theme.BACKGROUND
    assert style.lookup("Bar.TFrame", "background") == theme.BAR
    assert style.lookup("Bar.TLabel", "background") == theme.BAR
    assert style.lookup("Bar.TLabel", "foreground") == "#ffffff"
    assert style.lookup("Status.TFrame", "background") == theme.STATUS_FILL
    assert style.lookup("Status.TLabel", "background") == theme.STATUS_FILL
    for name in ("BarHint.TLabel", "Section.TLabel", "Title.TLabel"):
        ttk.Label(root, style=name)


def test_every_step_opens_with_a_title_and_one_line_of_explanation():
    from leakdeflator.gui.app import App

    window = start_window(App)
    try:
        window.withdraw()
        assert set(window.page_titles) == {"inputs", "findings", "results"}
        for name, (title, line) in window.page_titles.items():
            assert title.cget("style") == "Title.TLabel" and title.cget("text"), name
            assert line.cget("style") == "Hint.TLabel", name
        assert window.tagline == "How much did leakage inflate the score?"
    finally:
        window.destroy()


def test_the_theme_does_not_paint_over_our_colours():
    """sv-ttk recolours every existing widget once, when the window is first idle. If our labels exist by
    then, each gets the theme's grey and black written into it and its own style no longer counts."""
    pytest.importorskip("sv_ttk")
    from leakdeflator.gui.app import App

    window = start_window(App)
    try:
        window.withdraw()
        window.update()                                   # the moment the theme does its recolouring
        title, line = window.page_titles["inputs"]
        for label in (title, line):
            assert str(label.cget("background")) == "" and str(label.cget("foreground")) == ""
        assert window.header.cget("background") == theme.BACKGROUND
    finally:
        window.destroy()
