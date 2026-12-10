import sys

from gui_support import import_tkinter

import leakdeflator.__main__ as entry


def test_missing_tk_gives_install_help(monkeypatch, capsys):
    monkeypatch.setattr(entry, "has_tk", lambda: False)
    monkeypatch.setattr(entry.sys, "platform", "linux")
    assert entry.main() == 1
    err = capsys.readouterr().err
    assert "needs Tk" in err and "python3-tk" in err


def test_the_window_needs_no_chart_library(monkeypatch, capsys):
    """The answer page draws its own bars, so a missing matplotlib is not worth a word."""
    import_tkinter()
    opened = []
    monkeypatch.setattr(entry, "has_tk", lambda: True)
    monkeypatch.setattr(entry, "has_theme", lambda: True)
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    import leakdeflator.gui.app as app
    monkeypatch.setattr(app, "run", lambda: opened.append(True))
    assert entry.main() == 0
    assert opened and capsys.readouterr().err == ""


def test_tk_check_matches_this_python():
    try:
        import tkinter
        assert entry.has_tk() and tkinter
    except ImportError:
        assert not entry.has_tk()


def test_missing_theme_library_is_only_a_note(monkeypatch, capsys):
    import_tkinter()
    opened = []
    monkeypatch.setattr(entry, "has_tk", lambda: True)
    monkeypatch.setattr(entry, "has_theme", lambda: False)
    import leakdeflator.gui.app as app
    monkeypatch.setattr(app, "run", lambda: opened.append(True))
    assert entry.main() == 0
    err = capsys.readouterr().err
    assert opened and "sv-ttk" in err and "opens without it" in err


def test_nothing_is_said_when_everything_is_installed(monkeypatch, capsys):
    import_tkinter()
    monkeypatch.setattr(entry, "has_tk", lambda: True)
    monkeypatch.setattr(entry, "has_theme", lambda: True)
    import leakdeflator.gui.app as app
    monkeypatch.setattr(app, "run", lambda: None)
    assert entry.main() == 0
    assert capsys.readouterr().err == ""
