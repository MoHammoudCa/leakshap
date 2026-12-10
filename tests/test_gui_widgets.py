"""The window's own widgets, in situations the pages do not reach in the other tests."""
import pytest

from gui_support import import_tkinter, start_window

tkinter = import_tkinter(module_level=True)

from leakdeflator.gui.widgets import ScrollFrame  # noqa: E402


@pytest.fixture
def root():
    window = start_window(tkinter.Tk)
    window.withdraw()
    yield window
    window.destroy()


def test_a_hidden_window_packs_the_scroll_bar_once(root, monkeypatch):
    """On macOS a withdrawn window still has a size, but none of its widgets is mapped. The column asked
    whether its scroll bar was mapped to know whether it was packed, so it packed the bar again on every
    layout pass, each pack started another pass, and `update()` never returned (CI, 10 December 2026)."""
    frame = ScrollFrame(root)
    frame.pack(fill="both", expand=True)
    tkinter.Frame(frame.body, height=2000, width=100).pack()
    root.update_idletasks()
    monkeypatch.setattr(frame.bar, "winfo_ismapped", lambda: False)    # what macOS reports while hidden
    monkeypatch.setattr(frame.canvas, "winfo_height", lambda: 200)     # and the size it still has
    packed = []
    real_pack = frame.bar.pack
    monkeypatch.setattr(frame.bar, "pack", lambda *a, **k: (packed.append(1), real_pack(*a, **k)))
    for _ in range(3):
        frame._fit()
    assert len(packed) <= 1
    assert frame.bar.winfo_manager() == "pack"


def test_the_scroll_bar_goes_when_the_column_fits_again(root, monkeypatch):
    frame = ScrollFrame(root)
    frame.pack(fill="both", expand=True)
    content = tkinter.Frame(frame.body, height=2000, width=100)
    content.pack()
    root.update_idletasks()
    monkeypatch.setattr(frame.canvas, "winfo_height", lambda: 200)
    frame._fit()
    assert frame.bar.winfo_manager() == "pack"
    content.configure(height=50)
    root.update_idletasks()
    frame._fit()
    assert frame.bar.winfo_manager() == ""
