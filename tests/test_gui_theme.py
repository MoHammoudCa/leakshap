"""The window's look.

The window draws its own panels and buttons; the boxes the user types in are ttk widgets. With sv-ttk installed
those use the Sun Valley theme. Without it the window must still open, in a built-in theme, looking nearly the
same.
"""
import sys
from pathlib import Path

import pytest

from gui_support import import_tkinter, start_window

tkinter = import_tkinter(module_level=True)

from tkinter import font as tkfont  # noqa: E402
from tkinter import ttk  # noqa: E402

from leakdeflator.gui import theme  # noqa: E402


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


def test_the_plain_look_uses_clam(root, no_sun_valley):
    theme.apply(root)
    assert ttk.Style(root).theme_use() == "clam"


@pytest.mark.parametrize("with_library", [True, False])
def test_neither_look_keeps_a_theme_change_handler_on_the_window(root, monkeypatch, with_library):
    """Tk 8.6 on macOS binds the root's class so that every theme change re-sets the font chooser's layout, a
    theme change itself: with that binding left in, the plain look's `update()` never returned there."""
    if with_library:
        pytest.importorskip("sv_ttk")
    else:
        monkeypatch.setitem(sys.modules, "sv_ttk", None)
    root.tk.eval("ttk::style layout LoopFrame [ttk::style layout TFrame]")
    root.tk.eval("bind [winfo class .] <<ThemeChanged>> {+ttk::style layout LoopFrame [ttk::style layout LoopFrame]}")
    theme.apply(root)
    assert root.bind_class(root.winfo_class(), "<<ThemeChanged>>") == ""


@pytest.mark.parametrize("with_library", [True, False])
def test_both_looks_have_the_same_fonts_and_page_colour(root, monkeypatch, with_library):
    if with_library:
        pytest.importorskip("sv_ttk")
    else:
        monkeypatch.setitem(sys.modules, "sv_ttk", None)
    theme.apply(root)
    names = set(tkfont.names(root))
    assert set(theme.FONTS) | {"LDLink"} <= names
    style = ttk.Style(root)
    assert style.lookup("TFrame", "background") == theme.BACKGROUND
    assert style.lookup("TLabel", "background") == theme.BACKGROUND
    assert style.lookup("Panel.TFrame", "background") == theme.PANEL
    assert root.cget("background") == theme.BACKGROUND
    for name in ("Panel.TFrame", "Panel.TLabel", "Hint.TLabel", "Head.TLabel"):
        widget = ttk.Frame if name.endswith("TFrame") else ttk.Label
        widget(root, style=name)                          # an unknown layout raises TclError


def test_the_text_uses_a_font_this_computer_has(root):
    """Tk's own default is hard to read, and the theme asks for a font that exists on Windows 11 only."""
    theme.apply(root)
    family = theme.font_family(root)
    assert family in set(tkfont.families(root))
    wanted = tkfont.Font(root=root, family=family).actual("family")
    for name in theme.FONTS:
        assert tkfont.nametofont(name, root=root).actual("family") == wanted
    if theme.has_sun_valley():
        assert tkfont.nametofont("SunValleyBodyFont", root=root).actual("family") == wanted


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


def test_every_step_opens_with_a_title_and_one_line_under_it():
    from leakdeflator.gui.app import App

    window = start_window(App)
    try:
        window.withdraw()
        assert set(window.page_titles) == {"inputs", "findings", "results"}
        for name, (title, line) in window.page_titles.items():
            assert str(title.cget("font")) == "LDTitle" and title.cget("text"), name
            assert str(line.cget("font")) == "LDLead" and line.cget("foreground") == theme.HINT, name
        assert window.page_titles["inputs"][0].cget("text") == "What should we check?"
    finally:
        window.destroy()


def test_the_theme_does_not_paint_over_our_colours():
    """sv-ttk recolours every existing widget each time Tk announces a theme change. Left alone, that writes
    the theme's grey and black into our labels and canvases."""
    pytest.importorskip("sv_ttk")
    from leakdeflator.gui.app import App

    window = start_window(App)
    try:
        window.withdraw()
        window.update()                                   # the moment the theme would do its recolouring
        title, line = window.page_titles["inputs"]
        assert title.cget("foreground") == theme.INK and title.cget("background") == theme.BACKGROUND
        assert line.cget("foreground") == theme.HINT
        assert window.header.cget("background") == theme.BACKGROUND
        assert window.detect_button.cget("background") == theme.BACKGROUND
    finally:
        window.destroy()
