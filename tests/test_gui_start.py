from gui_support import import_tkinter

import leakdeflator.__main__ as entry


def test_missing_tk_gives_install_help(monkeypatch, capsys):
    monkeypatch.setattr(entry, "missing_parts", lambda: (False, True))
    monkeypatch.setattr(entry.sys, "platform", "linux")
    assert entry.main() == 1
    err = capsys.readouterr().err
    assert "needs Tk" in err and "python3-tk" in err


def test_missing_matplotlib_is_only_a_note(monkeypatch, capsys):
    import_tkinter()
    opened = []
    monkeypatch.setattr(entry, "missing_parts", lambda: (True, False))
    import leakdeflator.gui.app as app
    monkeypatch.setattr(app, "run", lambda: opened.append(True))
    assert entry.main() == 0
    assert opened and "matplotlib" in capsys.readouterr().err


def test_tk_check_matches_this_python():
    has_tk, _ = entry.missing_parts()
    try:
        import tkinter
        assert has_tk and tkinter
    except ImportError:
        assert not has_tk


def test_missing_theme_library_is_only_a_note(monkeypatch, capsys):
    import_tkinter()
    opened = []
    monkeypatch.setattr(entry, "missing_parts", lambda: (True, True))
    monkeypatch.setattr(entry, "has_theme", lambda: False)
    import leakdeflator.gui.app as app
    monkeypatch.setattr(app, "run", lambda: opened.append(True))
    assert entry.main() == 0
    err = capsys.readouterr().err
    assert opened and "sv-ttk" in err and "opens without it" in err


def test_nothing_is_said_when_everything_is_installed(monkeypatch, capsys):
    import_tkinter()
    monkeypatch.setattr(entry, "missing_parts", lambda: (True, True))
    monkeypatch.setattr(entry, "has_theme", lambda: True)
    import leakdeflator.gui.app as app
    monkeypatch.setattr(app, "run", lambda: None)
    assert entry.main() == 0
    assert capsys.readouterr().err == ""
