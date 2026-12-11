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
from leakdeflator.gui import controller as ctl  # noqa: E402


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
    assert app.step == "findings"
    assert {"exact_duplicates", "group_leakage"} <= set(app.finding_cards)

    app._quantify()
    wait(app)
    assert app.errors == []
    assert app.result is not None
    assert app.step == "results"
    assert len(app.share_bars) == len(app.result.shapley)
    assert app.result.metric == "roc_auc" and dict(app.facts)["Metric"] == "ROC AUC"
    assert str(app.export_button.cget("state")) == "normal"
    assert str(app.sensitivity_button.cget("state")) == "normal"

    monkeypatch.setattr("leakdeflator.gui.app.messagebox.showinfo", lambda *a, **k: None)
    out = tmp_path / "report"
    app.export_to(out)
    wait(app)
    report = json.loads((out / "report.json").read_text())
    assert report["results"]["scores"]["corrected"] == pytest.approx(app.result.corrected)

    zipped = tmp_path / "report.zip"                       # what the Export button now saves
    app.export_to(zipped)
    wait(app)
    import zipfile
    names = zipfile.ZipFile(zipped).namelist()
    assert "report/report.html" in names and "report/files/report.json" in names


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
    assert "stand-in model" in str(app.finding_cards["target_proxy"].call.cget("text"))
    app.proxy_vars["leak"].set(True)
    app._update_fixes()
    assert "stand-in model" in app.fixes_text.get()

    app._quantify()
    wait(app)
    assert app.errors == []
    assert app.verdict_text.get().startswith("The reported roc_auc 0.71")
    assert app.estimand_text.get().startswith("Their own predictions")
    assert ctl.estimand_detail(app.result).startswith("Estimand: reviewer-filter")
    assert dict(app.facts)["Reported (paper)"] == "0.71 (roc_auc)"
    (bar,) = app.share_bars                                 # one leak: nothing to compare "alone" with "last"
    assert bar.name == "Exact duplicates" and bar.part == 1.0 and bar.note.startswith("The only leak")
    assert "Target proxies (leak), stand-in model" in app.summary.get("1.0", "end")
    assert app.proxy_text.get().startswith("Target proxies (leak), stand-in model")
    assert app.verdict_panel.winfo_manager() and app.proxy_panel.winfo_manager()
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
    assert [box.cget("text") for box in app.finding_cards["id_leakage"].boxes] == ["record"]
    assert [box.cget("text") for box in app.finding_cards["missingness_proxy"].boxes] == ["lab"]
    assert app.finding_cards["target_encoding"].boxes == []
    assert app.fixes_names.get() == "Target encoding before the split"   # needs no tick
    assert app.fixes_head.get() == "1 leak to fix"

    app.proxy_vars["record"].set(True)
    app._update_fixes()
    assert app.fixes_head.get() == "2 leaks to fix" and "4 combinations" in app.fixes_text.get()
    assert app.fixes_names.get() == "ID leakage and target encoding before the split"

    app._quantify()
    wait(app)
    assert app.errors == []
    assert set(app.result.shapley) == {"id_leakage", "target_encoding"}
    assert {bar.name for bar in app.share_bars} == {"ID leakage", "Target encoding before the split"}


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
    assert str(app.page_titles["findings"][0].cget("text")) == "We found no leak in the data"
    assert app.script_panel.winfo_manager()                 # the script has its own panel, apart from the data
    assert app.script_lines[0][:3] == ("Preprocessing fitted before the split", "Found", "line 12")
    assert [line[1] for line in app.script_lines] == ["Found", "Found", "Possible"]

    app._quantify()
    wait(app)
    assert app.errors == [] and "Script train.py: 2 found, 1 possible." in app.result.summary()
    assert app.script_result_panel.winfo_manager()          # what the steps did to the score, apart from the leaks
    assert any("Measured with the tool's own model" in line[3] for line in app.script_result_lines)

    app.script_path.set(str(tmp_path / "nowhere.py"))      # a wrong path is a message, not a crash
    app._detect()
    wait(app)
    assert any("was not found" in str(error) for error in app.errors)


def test_bad_input_shows_a_message_not_a_crash(app, tmp_path):
    app.data_path.set(str(_write_case(tmp_path)))
    app.target.set("")
    app._detect()          # the typed path is read first, then the form is checked
    wait(app)
    app.update()
    assert app.errors == []                                 # written in the form, not in a pop-up
    assert app.form_error is not None and "target" in app.form_error[1]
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
