"""The script check inside an audit: the Python interface, the command line, the exports and the window."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from compare.script_cases import cases, example_data  # noqa: E402

from leakdeflator import Audit  # noqa: E402
from leakdeflator.cli import main  # noqa: E402
from leakdeflator.core.errors import InputError  # noqa: E402
from leakdeflator.gui import controller as ctl  # noqa: E402
from leakdeflator.io.templates import model_info_sheet  # noqa: E402


def script_text(rule: str, name: str) -> str:
    (case,) = [c for c in cases(rule) if c.name == name]
    return case.text


@pytest.fixture
def files(tmp_path):
    """A data file with a split column, a script that scales before the split, and a clean script."""
    data = example_data()
    data["split"] = np.where(np.random.default_rng(7).uniform(size=len(data)) < 0.75, "train", "test")
    data.to_csv(tmp_path / "data.csv", index=False)
    (tmp_path / "train.py").write_text(script_text("S1", "scaler_fit_transform"))
    (tmp_path / "clean.py").write_text(script_text("S12", "group_shuffle_split"))
    return tmp_path


def audit_with(files, script="train.py", **options):
    audit = Audit.from_files(files / "data.csv", split="split", target="y", script=files / script, **options)
    audit.detect()
    return audit


def test_an_audit_reads_the_script_next_to_the_data(files):
    audit = audit_with(files)
    found = {(linked.finding.rule, linked.finding.level, linked.evidence) for linked in audit.script_findings}
    assert ("S1", "found", "code only") in found
    assert ("S12", "found", "code and data") in found       # 'entity' has rows on both sides in this file
    group_note = next(linked.note for linked in audit.script_findings if linked.finding.rule == "S12")
    assert "Name 'entity' as the group column" in group_note

    result = audit.quantify(n_boot=0, n_repeats=0)
    assert result.inflation == 0            # script findings are reported; they are not players of the game
    report = result.to_dict()["script"]
    assert report["file"] == "train.py" and report["only_in_the_data"] == []
    assert {"rule", "title", "level", "line", "message", "fix", "evidence", "note"} <= set(report["findings"][0])
    summary = result.summary()
    assert "Script train.py: 2 found, 1 possible." in summary
    assert "! line 12: Preprocessing fitted before the split (code only)." in summary


def test_naming_the_group_column_lets_the_audit_measure_it(files):
    audit = audit_with(files, group_col="entity")
    (linked,) = [item for item in audit.script_findings if item.finding.rule == "S12"]
    assert linked.data_leaks == ("group_leakage",) and "Name 'entity'" not in linked.note


def test_a_clean_script_says_so(files):
    audit = audit_with(files, script="clean.py")
    assert [linked.finding.level for linked in audit.script_findings] == ["possible"]       # the time column
    result = audit.quantify(n_boot=0, n_repeats=0)
    assert "Script clean.py: 0 found, 1 possible." in result.summary()


def test_without_a_script_nothing_changes(files):
    audit = Audit.from_files(files / "data.csv", split="split", target="y")
    audit.detect()
    result = audit.quantify(n_boot=0, n_repeats=0)
    assert "script" not in result.to_dict() and "Script" not in result.summary()
    assert "script" not in audit.sources
    audit.export(files / "out")
    assert "script" not in (files / "out" / "reproduce.py").read_text()
    assert "test set used only" not in model_info_sheet(audit)


def test_a_script_that_cannot_be_read_stops_the_audit_at_once(files):
    with pytest.raises(InputError, match="was not found"):
        Audit.from_files(files / "data.csv", split="split", target="y", script=files / "nowhere.py")
    (files / "broken.py").write_text("def f(:\n")
    with pytest.raises(InputError, match="not valid Python"):
        Audit.from_files(files / "data.csv", split="split", target="y", script=files / "broken.py")
    audit = Audit.from_files(files / "data.csv", split="split", target="y")
    with pytest.raises(InputError, match="detect"):
        audit.read_script(files / "train.py")
    audit.detect()
    assert audit.read_script(files / "train.py")           # a script can also be added after the detection


def test_a_notebook_is_reported_by_cell(files):
    lines = script_text("S1", "scaler_fit_transform").splitlines(keepends=True)
    cells = [{"cell_type": "code", "source": lines[:9]}, {"cell_type": "markdown", "source": ["notes"]},
             {"cell_type": "code", "source": lines[9:]}]
    (files / "train.ipynb").write_text(json.dumps({"cells": cells, "nbformat": 4}))
    audit = audit_with(files, script="train.ipynb")
    result = audit.quantify(n_boot=0, n_repeats=0)
    assert "! cell 2, line 3: Preprocessing fitted before the split" in result.summary()


def test_command_line_and_export(files, capsys):
    out = files / "out"
    code = main([str(files / "data.csv"), "--split", "split", "--target", "y", "--script", str(files / "train.py"),
                 "--n-boot", "0", "--repeats", "0", "--out", str(out), "--copy-inputs"])
    assert code == 0
    printed = capsys.readouterr().out
    assert "Script train.py: 2 found, 1 possible." in printed

    report = json.loads((out / "report.json").read_text())
    assert Path(report["inputs"]["script"]).name == "train.py" and "script" in report["inputs"]["sha256"]
    assert [f["rule"] for f in report["results"]["script"]["findings"]] == ["S1", "S12", "S13"]
    assert (out / "inputs" / "train.py").read_text() == (files / "train.py").read_text()
    assert "script=HERE / 'inputs/train.py'," in (out / "reproduce.py").read_text()

    sheet = (out / "model_info_sheet.md").read_text()
    row = {line.split("|")[1].strip(): line.split("|")[2].strip() for line in sheet.splitlines() if line.startswith("| ")}
    assert row["L1.2 Is preprocessing fitted on training data only?"].startswith("Leak found in train.py, line 12:")
    assert row["L1.3 Is feature selection done on training data only?"] == "No leak found in train.py."
    assert row["Is the test set used only for the final score?"] == "No leak found in train.py."
    assert row["L1.1 Is there a separate test set?"].endswith("In the code: No leak found in train.py.")

    rerun = subprocess.run([sys.executable, "reproduce.py"], cwd=out, capture_output=True, text=True, timeout=300)
    assert rerun.returncode == 0, rerun.stderr[-500:]
    assert "Script train.py: 2 found, 1 possible." in rerun.stdout


def test_checking_a_script_on_its_own(files):
    run = subprocess.run([sys.executable, "-m", "leakdeflator.script", str(files / "train.py")],
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 1
    assert " ! line 12: Preprocessing fitted before the split" in run.stdout and "Fix: Split first." in run.stdout
    missing = subprocess.run([sys.executable, "-m", "leakdeflator.script", str(files / "nowhere.py")],
                             capture_output=True, text=True, timeout=120)
    assert missing.returncode == 2 and "was not found" in missing.stderr


def test_reviewer_report_has_a_script_section(files):
    from leakdeflator.io.report import review_content

    audit = Audit.review(files / "data.csv", split="split", target="y", reported="0.75", reported_metric="auc",
                         script=files / "train.py")
    audit.detect()
    audit.quantify(n_boot=0, n_repeats=0)
    content = review_content(audit)
    titles = [section["title"] for section in content["sections"]]
    assert titles.index("Script") == titles.index("Findings") + 1
    section = content["sections"][titles.index("Script")]
    assert section["table"]["rows"][0][:4] == ["line 12", "Preprocessing fitted before the split", "yes", "code only"]
    inputs = content["sections"][titles.index("Inputs")]["table"]["rows"]
    assert ["train.py", "script"] == inputs[-1][:2]


def test_rows_for_the_window(files):
    request = ctl.AuditRequest(data_path=str(files / "data.csv"), target="y", split_column="split",
                               script_path=str(files / "train.py"), n_boot=0, n_repeats=0)
    audit = ctl.build_audit(request)
    audit.detect()
    rows = ctl.script_rows(audit)
    assert rows[0][:3] == ("Script: Preprocessing fitted before the split", "Yes", "line 12")
    assert "Split first." in rows[0][3] and rows[0][3].endswith("(code only)")
    assert [row[1] for row in rows] == ["Yes", "Yes", "Possible"]

    without = ctl.build_audit(ctl.AuditRequest(data_path=str(files / "data.csv"), target="y", split_column="split"))
    without.detect()
    assert ctl.script_rows(without) == []
