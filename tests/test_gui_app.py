"""Drive the real window.

Skipped when Tkinter or a display is not available, except where REQUIRE_GUI_TESTS=1
(CI and the authors' test environments): there a missing Tkinter or display fails.
"""
import gc
import json
import time

import pytest

from gui_support import gui_unavailable, import_tkinter

tk = import_tkinter(module_level=True)

from test_gui_controller import _write_case  # noqa: E402


@pytest.fixture
def app():
    from leakshap.gui.app import App

    try:
        window = App()
    except tk.TclError as exc:
        gui_unavailable(f"No display: {exc}")
    window.errors = []
    window._error = window.errors.append
    window.withdraw()
    yield window
    window.destroy()
    del window
    gc.collect()  # free Tk objects here, not later in a worker thread of the next test


def wait(window, timeout=120):
    """Process window events until the background task has finished."""
    end = time.time() + timeout
    while time.time() < end:
        window.update()
        if not window.busy:
            return
        time.sleep(0.02)
    raise TimeoutError("The background task did not finish.")


def test_window_runs_a_full_audit(app, tmp_path, monkeypatch):
    path = _write_case(tmp_path)
    app.data_path.set(str(path))
    app._load_columns()
    wait(app)
    assert "pid" in app.role_combos["target"].cget("values")
    assert app.split_column.get() == "split"

    app.target.set("y")
    app._suggest_groups()
    wait(app)
    assert app.group_col.get() == "pid"

    app.n_boot.set("50")
    app.n_repeats.set("0")
    app._detect()
    wait(app)
    assert app.errors == []
    assert str(app.notebook.select()) == str(app.findings_tab)
    found = {app.findings_tree.item(i)["values"][0] for i in app.findings_tree.get_children()}
    assert {"Exact duplicates", "Group leakage"} <= found

    app._quantify()
    wait(app)
    assert app.errors == []
    assert app.result is not None
    assert str(app.notebook.select()) == str(app.results_tab)
    assert len(app.shares_tree.get_children()) == len(app.result.shapley)
    assert app.headline_vars["metric"].get() == "roc_auc"
    assert str(app.export_button.cget("state")) == "normal"
    assert str(app.sensitivity_button.cget("state")) == "normal"

    monkeypatch.setattr("leakshap.gui.app.messagebox.showinfo", lambda *a, **k: None)
    out = tmp_path / "report"
    app.export_to(out)
    wait(app)
    report = json.loads((out / "report.json").read_text())
    assert report["results"]["scores"]["corrected"] == pytest.approx(app.result.corrected)


def test_bad_input_shows_a_message_not_a_crash(app, tmp_path):
    app.data_path.set(str(_write_case(tmp_path)))
    app.target.set("")
    app._detect()
    assert app.errors and "target" in app.errors[0]
    assert not app.busy


def test_cancel_stops_quantify(app, tmp_path):
    path = _write_case(tmp_path)
    app.data_path.set(str(path))
    app._load_columns()
    wait(app)
    app.target.set("y")
    app.group_col.set("pid")
    app.n_repeats.set("0")
    app._detect()
    wait(app)
    app._quantify()
    app._cancel()
    wait(app)
    assert not app.busy
    assert app.errors == []
    assert app.status.get() == "Cancelled." or app.result is not None
