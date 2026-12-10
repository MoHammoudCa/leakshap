"""The export as one zip, and the plain-language report.html that opens it."""
import subprocess
import sys
import zipfile

from leakdeflator import Audit
from test_audit import _write_case


def _audit(tmp_path):
    case = _write_case(tmp_path)
    audit = Audit.from_files(case / "data.csv", split=case / "split.csv", target="y", group_col="pid", id_col="uid")
    audit.detect()
    audit.confirm_proxies([])
    audit.quantify(n_boot=50)
    return case, audit


def test_zip_holds_the_report_on_top_and_the_rest_in_files(tmp_path):
    case, audit = _audit(tmp_path)
    paths = audit.export(case / "out" / "My audit.zip", copy_inputs=True)
    assert [p.name for p in paths] == ["My audit.zip"]
    names = zipfile.ZipFile(paths[0]).namelist()
    assert "My audit/report.html" in names
    assert {"My audit/files/report.json", "My audit/files/reproduce.py", "My audit/files/cleaned_data.csv",
            "My audit/files/inputs/data.csv"} <= set(names)
    assert not any(n.endswith("report.html") and "/files/" in n for n in names)
    assert not (case / "out" / "My audit").exists()          # only the zip is left behind


def test_unzipped_export_reproduces(tmp_path):
    case, audit = _audit(tmp_path)
    zipped = audit.export(case / "audit.zip", copy_inputs=True)[0]
    zipfile.ZipFile(zipped).extractall(tmp_path / "moved")
    files = tmp_path / "moved" / "audit" / "files"
    run = subprocess.run([sys.executable, str(files / "reproduce.py")], capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr
    assert (files / "reproduced" / "report.json").exists()


def test_zip_without_inputs_points_at_the_original_files(tmp_path):
    case, audit = _audit(tmp_path)
    zipped = audit.export(case / "audit.zip", copy_inputs=False)[0]
    script = zipfile.ZipFile(zipped).read("audit/files/reproduce.py").decode()
    assert repr(str((case / "data.csv").resolve())) in script


def test_report_explains_the_result(tmp_path):
    case, audit = _audit(tmp_path)
    audit.export(case / "out")
    page = (case / "out" / "report.html").read_text()
    assert "With the leaks fixed" in page or "did not inflate" in page          # the window's headline
    assert "Exact duplicates" in page and "exact copies of training rows" in page
    assert "cleaned_data.csv" in page and "next to this report" in page
    assert "<details>" in page


def test_window_suggests_a_zip_name_and_says_what_to_open(tmp_path):
    from leakdeflator.gui import controller as ctl

    case, audit = _audit(tmp_path)
    name = ctl.export_name(audit)
    assert name.startswith("LeakDeflator report data ") and name.endswith(".zip")
    title, message = ctl.exported_message([case / "x.zip"])
    assert "report.html first" in message


def test_review_report_opens_with_the_verdict(tmp_path):
    import pandas as pd

    case = _write_case(tmp_path)
    data = pd.read_csv(case / "data.csv").drop(columns=["pid"])
    data.to_csv(case / "data.csv", index=False)
    audit = Audit.review(case / "data.csv", split=case / "split.csv", target="y", id_col="uid",
                         predictions=case / "preds.csv", reported="0.71", reported_metric="roc_auc")
    audit.detect()
    audit.confirm_proxies([])
    audit.quantify(n_boot=50)
    zipped = audit.export(case / "review.zip")[0]
    page = zipfile.ZipFile(zipped).read("review/report.html").decode()
    assert "Review of published work" in page and 'class="card verdict' in page
    assert "reviewer_report.html" in page
