"""The ID, missingness and target-encoding findings in the window's controller, the command line and the exports."""
import json
import subprocess
import sys

import pandas as pd
import pytest

from leakdeflator import Audit
from leakdeflator.cli import main
from leakdeflator.gui import controller as ctl
from leakdeflator.io.templates import model_info_sheet, safe_pipeline_script

from test_new_detectors import base, emptied, encode, sorted_ids


def write_case(tmp_path, n=1200, proxy=False, category=True):
    """A file with a sorted record number, a lab value emptied by outcome and a city encoded with all rows."""
    data, split, rng = base(n=n)
    data["record"] = sorted_ids(data, rng)
    data["lab"] = emptied(data, rng, 0.10, 0.92)
    data["city_rate"], city = encode(data, split, rng, n_categories=150)
    if category:
        data["city"] = "c" + city.astype(str)
    if proxy:
        data["outcome_score"] = data["y"] + 0.05 * rng.normal(size=n)
    data["split"] = split
    path = tmp_path / "data.csv"
    data.to_csv(path, index=False)
    return path


def audit_of(path, **options):
    audit = Audit.from_files(path, split="split", target="y", **options)
    audit.detect()
    return audit


def request(path, **options):
    return ctl.AuditRequest(data_path=str(path), target="y", split_column="split", n_boot=0, n_repeats=0, **options)


# controller

def test_new_leaks_have_readable_names():
    assert ctl.label("id_leakage") == "ID leakage"
    assert ctl.label("missingness_proxy") == "Missingness proxy"
    assert ctl.label("target_encoding") == "Target encoding before the split"


def test_flagged_columns_come_with_their_reason(tmp_path):
    audit = ctl.build_audit(request(write_case(tmp_path, proxy=True)))
    audit.detect()
    reasons = dict(ctl.flagged_columns(audit))
    assert reasons["record"] == "ID column"
    assert reasons["lab"] == "empty cells"
    assert reasons["outcome_score"] == "predicts the target alone"
    assert "city_rate" not in reasons        # an encoding is fixed without asking
    assert set(ctl.flagged_proxies(audit)) == {"record", "lab", "outcome_score"}


def test_planned_fixes_follow_the_ticked_columns(tmp_path):
    audit = ctl.build_audit(request(write_case(tmp_path, proxy=True)))
    audit.detect()
    assert ctl.planned_fixes(audit, []) == ["target_encoding"]
    assert ctl.planned_fixes(audit, ["record"]) == ["id_leakage", "target_encoding"]
    assert ctl.planned_fixes(audit, ["lab", "outcome_score", "record"]) == [
        "target_proxy", "id_leakage", "missingness_proxy", "target_encoding"]

    assert ctl.active_fixes(audit) == ["target_encoding"]
    audit.confirm_proxies(["record", "lab"])
    assert ctl.active_fixes(audit) == ["id_leakage", "missingness_proxy", "target_encoding"]


def test_finding_rows_name_the_new_leaks(tmp_path):
    audit = ctl.build_audit(request(write_case(tmp_path)))
    rows = {row[0]: row for row in ctl.finding_rows(audit.detect())}
    for name in ("ID leakage", "Missingness proxy", "Target encoding before the split"):
        assert rows[name][1] == "Yes"


def test_predictions_file_leaves_column_fixes_out_of_the_plan(tmp_path):
    path = write_case(tmp_path)
    data = pd.read_csv(path)
    test = data.index[data["split"] == "test"]
    score = data.loc[test, "city_rate"]
    pd.DataFrame({"row_id": test, "prediction": (score > 0.5).astype(int), "score": score}).to_csv(
        tmp_path / "preds.csv", index=False)
    audit = ctl.build_audit(request(path, predictions_path=str(tmp_path / "preds.csv")))
    audit.detect()
    assert dict(ctl.flagged_columns(audit))["record"] == "ID column"
    assert ctl.planned_fixes(audit, ["record", "lab"]) == []


# command line

def test_cli_lists_flagged_columns_with_reasons(tmp_path, capsys):
    path = write_case(tmp_path)
    assert main([str(path), "--split", "split", "--target", "y", "--n-boot", "0", "--repeats", "0"]) == 0
    out = capsys.readouterr().out
    assert "record (ID column)" in out and "lab (empty cells)" in out
    assert "--drop-proxies all" in out
    assert "target_encoding" in out          # fixed without asking, so it has a share
    assert "id_leakage" not in out           # kept until the user asks to drop it


def test_cli_drop_all_covers_ids_and_emptiness(tmp_path, capsys):
    path = write_case(tmp_path)
    out_dir = tmp_path / "out"
    code = main([str(path), "--split", "split", "--target", "y", "--n-boot", "0", "--repeats", "0",
                 "--drop-proxies", "all", "--out", str(out_dir)])
    assert code == 0
    report = json.loads((out_dir / "report.json").read_text())
    assert set(report["results"]["shapley"]) == {"id_leakage", "missingness_proxy", "target_encoding"}
    assert report["settings"]["confirmed_proxies"] == ["record", "lab"]
    findings = {f["leak_type"]: f for f in report["results"]["findings"]}
    assert findings["target_encoding"]["details"]["columns"]["city_rate"]["source"] == "city"
    assert findings["id_leakage"]["details"]["flagged"] == ["record"]


# exports

def test_info_sheet_answers_for_the_new_leaks(tmp_path):
    audit = audit_of(write_case(tmp_path))
    audit.confirm_proxies(["record", "lab"])
    audit.quantify(n_boot=0, n_repeats=0)
    sheet = model_info_sheet(audit)
    encoding = next(line for line in sheet.splitlines() if "target encoding" in line.lower() and line.startswith("| L1.2"))
    assert "Leak found." in encoding and "city_rate" in encoding
    features = next(line for line in sheet.splitlines() if line.startswith("| L2"))
    assert "record" in features and "lab" in features


def test_safe_pipeline_rebuilds_the_encoding_and_drops_the_columns(tmp_path):
    path = write_case(tmp_path)
    audit = audit_of(path)
    audit.confirm_proxies(["record", "lab"])
    result = audit.quantify(n_boot=0, n_repeats=0)
    out = tmp_path / "out"
    audit.export(out)
    script = (out / "safe_pipeline.py").read_text()
    assert "DROPPED_COLUMNS = ['record', 'lab']" in script
    assert "'city_rate'" in script and "'city'" in script

    run = subprocess.run([sys.executable, str(out / "safe_pipeline.py")], capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stderr
    score = float(run.stdout.strip().rsplit(" ", 1)[-1])
    assert score == pytest.approx(result.corrected, abs=0.04)
    assert score < result.leaky - 0.05


def test_safe_pipeline_drops_an_encoding_without_its_category(tmp_path):
    audit = audit_of(write_case(tmp_path, category=False))
    audit.quantify(n_boot=0, n_repeats=0)
    script = safe_pipeline_script(audit, tmp_path)
    assert "DROPPED_COLUMNS = ['city_rate']" in script
    assert "REBUILT_ENCODINGS = {}" in script


def test_safe_pipeline_is_unchanged_in_shape_without_these_leaks(tmp_path):
    data, split, _ = base(n=600)
    data["split"] = split
    path = tmp_path / "plain.csv"
    data.to_csv(path, index=False)
    audit = audit_of(path)
    audit.quantify(n_boot=0, n_repeats=0)
    script = safe_pipeline_script(audit, tmp_path)
    assert "DROPPED_COLUMNS = []" in script and "REBUILT_ENCODINGS = {}" in script


def test_reviewer_report_says_what_cannot_be_measured(tmp_path):
    from leakdeflator.io.report import review_content

    path = write_case(tmp_path)
    data = pd.read_csv(path)
    test = data.index[data["split"] == "test"]
    score = data.loc[test, "city_rate"]
    pd.DataFrame({"row_id": test, "prediction": (score > 0.5).astype(int), "score": score}).to_csv(
        tmp_path / "preds.csv", index=False)
    audit = Audit.review(path, split="split", target="y", predictions=tmp_path / "preds.csv",
                         reported="0.90", reported_metric="auc")
    audit.detect()
    audit.confirm_proxies(["record"])
    audit.quantify(n_boot=0)
    audit.proxy_side_check(n_boot=0)
    content = review_content(audit)
    limits = next(s for s in content["sections"] if s["title"] == "Limitations")["bullets"]
    assert any("target encoding" in line and "without the predictions file" in line for line in limits)
    assert audit.proxy_check.columns == ["record"]
    assert any(s["title"] == "Flagged features (stand-in model)" for s in content["sections"])
