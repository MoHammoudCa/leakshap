"""Drive the real window.

Skipped when Tkinter or a display is not available, except where REQUIRE_GUI_TESTS=1
(CI and the authors' test environments): there a missing Tkinter or display fails.
"""
import gc
import json
import time

import pytest

from gui_support import import_tkinter, start_window

import_tkinter(module_level=True)   # skip (or fail, when required) without Tkinter

from test_gui_controller import _write_case  # noqa: E402


@pytest.fixture
def app():
    from leakdeflator.gui.app import App

    window = start_window(App)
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
    assert app.title() == "LeakDeflator: data-leakage audit"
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

    monkeypatch.setattr("leakdeflator.gui.app.messagebox.showinfo", lambda *a, **k: None)
    out = tmp_path / "report"
    app.export_to(out)
    wait(app)
    report = json.loads((out / "report.json").read_text())
    assert report["results"]["scores"]["corrected"] == pytest.approx(app.result.corrected)


def test_window_reviews_someone_elses_files(app, tmp_path, monkeypatch):
    import pandas as pd
    from test_audit import _write_case as write_review_case

    case = write_review_case(tmp_path)
    data = pd.read_csv(case / "data.csv").drop(columns=["pid"])
    data["leak"] = data["y"]
    data.to_csv(case / "data.csv", index=False)

    app.review_mode.set("review")
    app._review_changed()
    assert app.metric.get() == "auto" and str(app.metric_combo.cget("state")) == "disabled"
    app.data_path.set(str(case / "data.csv"))
    app._load_columns()
    wait(app)
    app.split_mode.set("file")
    app.split_file.set(str(case / "split.csv"))
    app._split_mode_changed()
    app.predictions_path.set(str(case / "preds.csv"))
    assert app.estimand_hint.get().startswith("Their predictions, filtered")
    app.target.set("y")
    app.id_col.set("uid")
    app.reported_text.set("0.71")
    app.reported_metric.set("roc_auc")
    app.n_boot.set("50")
    app.n_repeats.set("0")

    app._detect()
    wait(app)
    assert app.errors == []
    assert "stand-in model" in app.proxy_frame.cget("text")
    app.proxy_vars["leak"].set(True)
    app._update_fixes()
    assert "stand-in model" in app.fixes_text.get()

    app._quantify()
    wait(app)
    assert app.errors == []
    assert app.verdict_text.get().startswith("The reported roc_auc 0.71")
    assert app.estimand_text.get().startswith("Estimand: reviewer-filter")
    assert app.headline_vars["reported"].get() == "0.71 (roc_auc)"
    assert "Target proxies (leak), stand-in model" in app.summary.get("1.0", "end")
    assert app.copy_inputs.get() is True

    monkeypatch.setattr("leakdeflator.gui.app.messagebox.showinfo", lambda *a, **k: None)
    out = tmp_path / "review"
    app.export_to(out)
    wait(app)
    assert (out / "reviewer_report.html").exists() and (out / "inputs" / "preds.csv").exists()
    report = json.loads((out / "report.json").read_text())
    assert report["proxy_side_check"]["columns"] == ["leak"]


def test_window_lets_the_user_drop_an_id_column(app, tmp_path):
    from test_new_detectors_interface import write_case

    app.data_path.set(str(write_case(tmp_path)))
    app._load_columns()
    wait(app)
    app.target.set("y")
    app.n_boot.set("0")
    app.n_repeats.set("0")
    app._detect()
    wait(app)
    assert app.errors == []
    boxes = {box.cget("text") for box in app.proxy_frame.winfo_children()}
    assert boxes == {"record (ID column)", "lab (empty cells)"}
    assert "ID leakage" not in app.fixes_text.get()
    assert "Target encoding before the split" in app.fixes_text.get()   # needs no tick

    app.proxy_vars["record"].set(True)
    app._update_fixes()
    assert "(2, 4 combinations)" in app.fixes_text.get() and "ID leakage" in app.fixes_text.get()

    app._quantify()
    wait(app)
    assert app.errors == []
    assert set(app.result.shapley) == {"id_leakage", "target_encoding"}
    shares = {app.shares_tree.item(i)["values"][0] for i in app.shares_tree.get_children()}
    assert shares == {"ID leakage", "Target encoding before the split"}


def test_window_reads_a_script_next_to_the_data(app, tmp_path):
    import sys
    from pathlib import Path

    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from compare.script_cases import cases, example_data

    data = example_data()
    data["split"] = np.where(np.random.default_rng(7).uniform(size=len(data)) < 0.75, "train", "test")
    data.to_csv(tmp_path / "data.csv", index=False)
    (case,) = [c for c in cases("S1") if c.name == "scaler_fit_transform"]
    (tmp_path / "train.py").write_text(case.text)

    app.data_path.set(str(tmp_path / "data.csv"))
    app._load_columns()
    wait(app)
    app.target.set("y")
    app.script_path.set(str(tmp_path / "train.py"))
    app.n_boot.set("0")
    app.n_repeats.set("0")
    app._detect()
    wait(app)
    assert app.errors == []
    rows = [app.findings_tree.item(i)["values"] for i in app.findings_tree.get_children()]
    script_rows = [row for row in rows if str(row[0]).startswith("Script: ")]
    assert script_rows[0][:3] == ["Script: Preprocessing fitted before the split", "Yes", "line 12"]
    assert [row[1] for row in script_rows] == ["Yes", "Yes", "Possible"]

    app._quantify()
    wait(app)
    assert app.errors == [] and "Script train.py: 2 found, 1 possible." in app.result.summary()

    app.script_path.set(str(tmp_path / "nowhere.py"))      # a wrong path is a message, not a crash
    app._detect()
    wait(app)
    assert any("was not found" in str(error) for error in app.errors)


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
