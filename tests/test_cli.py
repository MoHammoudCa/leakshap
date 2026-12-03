import json

import pandas as pd
from test_audit import _write_case

from leakdeflator.cli import main


def test_cli_full_run(tmp_path, capsys):
    case = _write_case(tmp_path)
    code = main([str(case / "data.csv"), "--split", str(case / "split.csv"), "--target", "y",
                 "--group", "pid", "--id", "uid", "--n-boot", "50", "--repeats", "0",
                 "--out", str(case / "out")])
    out = capsys.readouterr().out
    assert code == 0
    assert "Mode: retrain" in out and "group_leakage" in out
    report = json.loads((case / "out" / "report.json").read_text())
    assert report["results"]["inflation"]["value"] is not None


def test_cli_fail_above_for_ci(tmp_path):
    case = _write_case(tmp_path)
    code = main([str(case / "data.csv"), "--split", str(case / "split.csv"), "--target", "y",
                 "--group", "pid", "--id", "uid", "--n-boot", "0", "--repeats", "0", "--fail-above", "0.0"])
    assert code == 1


def test_cli_reviewer_mode_and_proxy_message(tmp_path, capsys):
    case = _write_case(tmp_path)
    data = pd.read_csv(case / "data.csv").drop(columns=["pid"])
    data["leak"] = data["y"]
    data.to_csv(case / "leaky.csv", index=False)
    code = main([str(case / "leaky.csv"), "--split", str(case / "split.csv"), "--target", "y", "--id", "uid",
                 "--n-boot", "0", "--repeats", "0"])
    assert code == 0
    assert "--drop-proxies" in capsys.readouterr().out

    code = main([str(case / "data.csv"), "--split", str(case / "split.csv"), "--target", "y", "--id", "uid",
                 "--predictions", str(case / "preds.csv"), "--n-boot", "0"])
    assert code == 0


def test_cli_reports_input_errors(tmp_path, capsys):
    case = _write_case(tmp_path)
    code = main([str(case / "data.csv"), "--split", str(case / "split.csv"), "--target", "nope"])
    assert code == 2
    assert "Error:" in capsys.readouterr().err


def test_cli_interval_method(tmp_path):
    case = _write_case(tmp_path)
    code = main([str(case / "data.csv"), "--split", str(case / "split.csv"), "--target", "y",
                 "--group", "pid", "--id", "uid", "--n-boot", "100", "--repeats", "0",
                 "--ci-method", "percentile", "--out", str(case / "out")])
    assert code == 0
    report = json.loads((case / "out" / "report.json").read_text())
    assert report["settings"]["ci_method"] == "percentile"
    assert report["results"]["bootstrap"]["ci_method"] == "percentile"
    assert "ci_method='percentile'" in (case / "out" / "reproduce.py").read_text()
