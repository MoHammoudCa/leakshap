"""Reviewer mode (WP3): named estimands, the consistency check, input fingerprints, the
reviewer report, and the cleaned-data and removed-rows export."""
import hashlib
import json
import shutil
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_audit import _write_case

from leakdeflator import Audit, InputError
from leakdeflator.cli import main
from leakdeflator.core.audit import ReviewInfo, check_consistency
from leakdeflator.gui import controller as ctl

N_BOOT = 200
SECTIONS = ["Reproduction check", "Inputs", "Scores", "Findings", "Leak shares", "Target proxies (stand-in model)",
            "Limitations", "How to reproduce"]


def review(case, reported="0.9", metric="auc", predictions=True, **kwargs):
    return Audit.review(case / "data.csv", split=case / "split.csv", target="y", reported=reported,
                        reported_metric=metric, predictions=case / "preds.csv" if predictions else None,
                        id_col="uid", **kwargs)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def without_pid(case):
    """The case without its patient column, so the test copies are plain duplicates."""
    pd.read_csv(case / "data.csv").drop(columns=["pid"]).to_csv(case / "data.csv", index=False)
    return case


# --- estimands -------------------------------------------------------------------------------

def test_review_names_the_estimand(tmp_path):
    case = _write_case(tmp_path)
    filtered = review(case)
    assert filtered.estimand == "reviewer_filter" and filtered.mode == "predictions"
    surrogate = review(case, predictions=False)
    assert surrogate.estimand == "reviewer_surrogate" and surrogate.mode == "retrain"
    own = Audit.from_files(case / "data.csv", split=case / "split.csv", target="y", id_col="uid")
    assert own.estimand == "own_work" and own.review_info is None


def test_every_score_carries_its_estimand(tmp_path):
    case = _write_case(tmp_path)
    audit = review(case)
    audit.detect()
    result = audit.quantify(n_boot=N_BOOT)
    report = result.to_dict()
    assert report["estimand"] == "reviewer_filter"
    assert report["scores"]["reported"] == pytest.approx(0.9)
    assert report["scores"]["reproduced"] == pytest.approx(result.leaky)
    assert "the authors' predictions" in result.summary()

    surrogate = review(case, predictions=False)
    surrogate.detect()
    text = surrogate.quantify(n_boot=0, n_repeats=0).summary()
    assert "stand-in model" in text and "not the authors' model" in text


# --- consistency check -----------------------------------------------------------------------

def test_rounding_range_of_the_reported_score():
    assert ReviewInfo.parse("0.97", "roc_auc").reported_range == pytest.approx((0.965, 0.975))
    assert ReviewInfo.parse(0.9734, "roc_auc").reported_range == pytest.approx((0.97335, 0.97345))
    percent = ReviewInfo.parse("97.3%", "accuracy")
    assert percent.reported == pytest.approx(0.973)
    assert percent.reported_range == pytest.approx((0.9725, 0.9735))
    with pytest.raises(InputError, match="number"):
        ReviewInfo.parse("high", "roc_auc")


def test_consistency_rule():
    interval = (0.9731, 0.9737)
    ok = check_consistency(ReviewInfo.parse("0.97", "roc_auc"), 0.9734, interval, "reviewer_filter")
    assert ok.status == "consistent"
    bad = check_consistency(ReviewInfo.parse("0.96", "roc_auc"), 0.9734, interval, "reviewer_filter")
    assert bad.status == "not_reproduced" and "could not be reproduced" in bad.message
    assert "0.96" in bad.message and "0.973" in bad.message
    unchecked = check_consistency(ReviewInfo.parse("0.97", "roc_auc"), None, None, "reviewer_surrogate")
    assert unchecked.status == "not_checked"


def test_an_unreproduced_score_is_the_first_message(tmp_path):
    case = _write_case(tmp_path)
    first = review(case)
    first.detect()
    reproduced = first.quantify(n_boot=N_BOOT).reproduced

    same = review(case, reported=f"{reproduced:.4f}")
    same.detect()
    assert same.quantify(n_boot=N_BOOT).consistency.status == "consistent"

    moved = review(case, reported=f"{max(reproduced - 0.3, 0.0):.2f}")
    moved.detect()
    result = moved.quantify(n_boot=N_BOOT)
    assert result.consistency.status == "not_reproduced"
    assert result.summary().splitlines()[0].startswith("The reported")


def test_the_reported_metric_must_fit_the_task(tmp_path):
    case = _write_case(tmp_path)
    with pytest.raises(InputError, match="does not apply"):
        review(case, metric="r2")
    with pytest.raises(InputError, match="Unknown metric"):
        review(case, metric="pr_auc")
    audit = review(case)
    audit.detect()
    with pytest.raises(InputError, match="reported metric"):
        audit.quantify(metric="accuracy", n_boot=0)


# --- fingerprints, report, export folder -----------------------------------------------------

def test_input_fingerprints(tmp_path):
    case = _write_case(tmp_path)
    audit = review(case)
    audit.detect()
    audit.quantify(n_boot=N_BOOT)
    expected = {"data": sha256(case / "data.csv"), "split": sha256(case / "split.csv"),
                "predictions": sha256(case / "preds.csv")}
    assert audit.sources["sha256"] == expected
    out = tmp_path / "out"
    audit.export(out)
    report = json.loads((out / "report.json").read_text())
    assert report["inputs"]["sha256"] == expected
    text = (out / "reviewer_report.md").read_text()
    assert all(value in text for value in expected.values())


def test_a_corrupted_copy_is_caught(tmp_path, monkeypatch):
    import leakdeflator.io.repro as repro

    case = _write_case(tmp_path)
    audit = review(case)
    audit.detect()
    audit.quantify(n_boot=0)
    monkeypatch.setattr(repro.shutil, "copy2", lambda src, dst: Path(dst).write_text("not the data"))
    with pytest.raises(InputError, match="SHA-256"):
        audit.export(tmp_path / "out")


def test_a_moved_reviewer_folder_reproduces(tmp_path):
    case = tmp_path / "case"
    case.mkdir()
    without_pid(_write_case(case))                # plain duplicates, so the corrected score is defined
    audit = review(case)
    audit.detect()
    result = audit.quantify(n_boot=N_BOOT)
    audit.export(tmp_path / "review")
    moved = Path(shutil.move(str(tmp_path / "review"), str(tmp_path / "elsewhere")))
    shutil.rmtree(case)                          # only the copies in the folder are left
    run = subprocess.run([sys.executable, "reproduce.py"], cwd=moved, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr
    again = json.loads((moved / "reproduced" / "report.json").read_text())
    for key in ("reproduced", "leaky", "corrected"):
        assert again["results"]["scores"][key] == pytest.approx(getattr(result, key))
    assert again["results"]["consistency"]["status"] == result.consistency.status


def test_cli_and_gui_give_the_api_result(tmp_path):
    case = _write_case(tmp_path)
    audit = review(case, reported="0.6")
    audit.detect()
    api = audit.quantify(n_boot=N_BOOT, n_repeats=0).to_dict()["scores"]

    code = main([str(case / "data.csv"), "--split", str(case / "split.csv"), "--target", "y", "--id", "uid",
                 "--predictions", str(case / "preds.csv"), "--reported", "0.6", "--reported-metric", "auc",
                 "--n-boot", str(N_BOOT), "--repeats", "0", "--out", str(tmp_path / "cli")])
    assert code == 0
    cli = json.loads((tmp_path / "cli" / "report.json").read_text())["results"]["scores"]

    request = ctl.AuditRequest(data_path=str(case / "data.csv"), target="y", split_file=str(case / "split.csv"),
                               id_col="uid", predictions_path=str(case / "preds.csv"), review=True,
                               reported_text="0.6", reported_metric="roc_auc", n_boot=N_BOOT, n_repeats=0)
    gui_audit = ctl.build_audit(request)
    gui_audit.detect()
    gui = gui_audit.quantify(n_boot=request.n_boot, n_repeats=request.n_repeats).to_dict()["scores"]
    for key in ("reported", "reproduced", "leaky", "corrected"):
        assert api[key] == pytest.approx(cli[key])
        assert api[key] == pytest.approx(gui[key])


def test_proxy_side_check_is_labelled_and_outside_the_game(tmp_path):
    case = _write_case(tmp_path)
    data = pd.read_csv(case / "data.csv")
    data["leak"] = data["y"]
    data.to_csv(case / "data.csv", index=False)
    audit = review(case)
    findings = {f.leak_type: f for f in audit.detect()}
    assert findings["target_proxy"].detected
    audit.confirm_proxies(["leak"])
    result = audit.quantify(n_boot=N_BOOT)
    assert "target_proxy" not in result.game.players
    check = audit.proxy_side_check(n_boot=N_BOOT)
    assert check.columns == ["leak"] and "stand-in" in check.label
    assert check.delta > 0 and check.delta_ci[0] <= check.delta <= check.delta_ci[1]
    out = tmp_path / "out"
    audit.export(out)
    report = json.loads((out / "report.json").read_text())
    assert report["proxy_side_check"]["columns"] == ["leak"]
    headings = [line[3:] for line in (out / "reviewer_report.md").read_text().splitlines() if line.startswith("## ")]
    assert headings == SECTIONS


class Headings(HTMLParser):
    def __init__(self):
        super().__init__()
        self.h2, self.inside = [], False

    def handle_starttag(self, tag, attrs):
        if tag == "h2":
            self.inside = True
            self.h2.append("")

    def handle_endtag(self, tag):
        if tag == "h2":
            self.inside = False

    def handle_data(self, data):
        if self.inside:
            self.h2[-1] += data


def test_reviewer_report_sections_in_markdown_and_html(tmp_path):
    case = _write_case(tmp_path)
    audit = review(case)
    audit.detect()
    audit.quantify(n_boot=N_BOOT)
    out = tmp_path / "out"
    audit.export(out)
    md = (out / "reviewer_report.md").read_text()
    headings = [line[3:] for line in md.splitlines() if line.startswith("## ")]
    assert headings == [s for s in SECTIONS if s != "Target proxies (stand-in model)"]   # no side check was run
    parser = Headings()
    parser.feed((out / "reviewer_report.html").read_text())
    assert parser.h2 == headings

    own = Audit.from_files(case / "data.csv", split=case / "split.csv", target="y", id_col="uid")
    own.detect()
    own.quantify(n_boot=0, n_repeats=0)
    own.export(tmp_path / "own")
    assert not (tmp_path / "own" / "reviewer_report.md").exists()


# --- cleaned data and removed rows -----------------------------------------------------------

def exported(audit, folder):
    audit.export(folder)
    return pd.read_csv(folder / "cleaned_data.csv"), pd.read_csv(folder / "removed_rows.csv")


def test_cleaned_and_removed_rows_hold_every_row_once(tmp_path):
    case = without_pid(_write_case(tmp_path))
    audit = Audit.from_files(case / "data.csv", split=case / "split.csv", target="y", id_col="uid")
    audit.detect()
    audit.quantify(n_boot=0, n_repeats=0)
    cleaned, removed = exported(audit, tmp_path / "out")
    data = pd.read_csv(case / "data.csv")
    assert list(cleaned.columns) == ["row_id"] + list(data.columns)
    assert list(removed.columns) == ["row_id", "split_before", "reason", "detail"]
    ids = list(cleaned["row_id"]) + list(removed["row_id"])
    assert sorted(ids) == sorted(data["uid"]) and len(set(ids)) == len(ids)

    copies = removed[removed["reason"] == "exact_duplicates"]
    assert len(copies) == 15 and set(copies["split_before"]) == {"test"}
    by_id = data.set_index("uid")
    for row_id, detail in zip(copies["row_id"], copies["detail"]):
        original = detail.removeprefix("copy of training row ")
        assert (by_id.loc[row_id, ["x", "x2"]] == by_id.loc[original, ["x", "x2"]]).all()


def test_removed_rows_in_reviewer_filter_are_test_rows(tmp_path):
    case = without_pid(_write_case(tmp_path))
    audit = review(case)
    audit.detect()
    audit.quantify(n_boot=0)
    cleaned, removed = exported(audit, tmp_path / "out")
    assert len(removed) > 0 and set(removed["split_before"]) == {"test"}
    assert "exact_duplicates" in set(removed["reason"])
    assert len(cleaned) + len(removed) == len(pd.read_csv(case / "data.csv"))


def test_removed_rows_name_oversampling_and_the_temporal_gap(tmp_path):
    from test_oversampling import imbalanced

    state, synthetic = imbalanced(seed=0, oversample=True)
    audit = Audit(state)
    audit.detect()
    removed = audit.removed_rows()
    synthetic_ids = set(np.flatnonzero(synthetic))
    found = set(removed.loc[removed["reason"] == "oversampling", "row_id"])
    assert found and found <= synthetic_ids
    assert removed.loc[removed["reason"] == "oversampling", "detail"].str.startswith("synthetic row").all()

    days = pd.date_range("2021-01-01", periods=100, freq="D")
    rng = np.random.default_rng(1)
    data = pd.DataFrame({"when": days, "x": rng.normal(size=100), "y": rng.normal(size=100)})
    order = rng.permutation(100)
    from leakdeflator.core.state import AuditState

    timed = Audit(AuditState(data, "y", np.sort(order[:80]), np.sort(order[80:]), time_col="when"))
    timed.detect(temporal_gap=3 * 86400)
    gap = timed.removed_rows()
    assert len(gap) == 3 and set(gap["reason"]) == {"temporal_leakage"} and set(gap["split_before"]) <= {"train"}


@pytest.mark.parametrize("reported, metric", [("1.2", "auc"), ("101%", "accuracy"), ("-0.1", "f1")])
def test_an_impossible_reported_score_is_an_input_error(tmp_path, reported, metric):
    case = _write_case(tmp_path)
    with pytest.raises(InputError, match="impossible"):
        review(case, reported=reported, metric=metric)


def test_consistency_has_a_real_interval_when_the_fixes_empty_the_test_set(tmp_path):
    # every patient is in both train and test, so the hidden-group filter leaves no usable test set
    case = _write_case(tmp_path)
    audit = review(case, reported="0.60")
    audit.detect()
    result = audit.quantify(n_boot=N_BOOT)
    lo, hi = result.consistency.interval
    assert lo < result.reproduced < hi                         # the reproduced score's own bootstrap
    assert result.baseline is None                             # nothing left to compare with random removal
    assert len(result.warnings) == 1 and result.warnings[0].startswith("The fixes remove every test row")
