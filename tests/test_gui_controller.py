import math

import numpy as np
import pandas as pd
import pytest

from leakdeflator import InputError
from leakdeflator.gui import controller as ctl


def _write_case(tmp_path, proxy=False):
    """Patients with several rows each, a random row-level split, and 15 training rows copied into test."""
    rng = np.random.default_rng(3)
    pid = np.repeat(np.arange(60), 5)
    signal = np.repeat(rng.normal(size=60), 5)
    data = pd.DataFrame({
        "pid": pid,
        "x": signal + 0.3 * rng.normal(size=300),
        "x2": rng.normal(size=300),
        "y": (signal + rng.normal(size=300) > 0).astype(int),
    })
    if proxy:
        data["leaky_flag"] = data["y"]
    order = rng.permutation(300)
    split = np.array(["train"] * 300, dtype=object)
    split[order[230:]] = "test"
    copies = data.iloc[order[:15]]
    data = pd.concat([data, copies], ignore_index=True)
    data["split"] = np.concatenate([split, ["test"] * 15])
    path = tmp_path / "data.csv"
    data.to_csv(path, index=False)
    return path


def test_inspect_table_guesses_split_column(tmp_path):
    info = ctl.inspect_table(_write_case(tmp_path))
    assert info.split_guess == "split"
    assert info.n_rows == 315
    assert "pid" in info.columns


def test_group_suggestions_find_patient_column(tmp_path):
    assert "pid" in ctl.group_suggestions(_write_case(tmp_path), "y")
    assert ctl.group_suggestions(_write_case(tmp_path), "missing") == []


def test_optional_treats_none_choice_as_missing():
    assert ctl.optional(ctl.NONE) is None
    assert ctl.optional("  ") is None
    assert ctl.optional("pid") == "pid"


@pytest.mark.parametrize("change, message", [
    ({"target": ""}, "target"),
    ({"split_column": None}, "split"),
    ({"split_file": "also.csv"}, "split"),
    ({"group_col": "y"}, "both"),
    ({"n_boot": -1}, "negative"),
    ({"metric": "nonsense"}, "metric"),
    ({"ci_method": "studentized"}, "interval method"),
    ({"date_format": "dd/mm/yyyy"}, "date format"),
    ({"review": True}, "reported score"),
    ({"review": True, "reported_text": "0.9"}, "metric of the reported score"),
    ({"review": True, "reported_text": "high", "reported_metric": "roc_auc"}, "must be a number"),
    ({"review": True, "reported_text": "0.9", "reported_metric": "roc_auc", "metric": "accuracy"}, "auto"),
])
def test_request_validation_gives_plain_messages(tmp_path, change, message):
    path = _write_case(tmp_path)
    fields = {"data_path": str(path), "target": "y", "split_column": "split"}
    fields.update(change)
    with pytest.raises(InputError, match=message):
        ctl.AuditRequest(**fields).validate()


def test_full_audit_through_the_controller(tmp_path):
    request = ctl.AuditRequest(data_path=str(_write_case(tmp_path)), target="y", split_column="split",
                               group_col="pid", n_boot=50, n_repeats=0)
    audit = ctl.build_audit(request)
    findings = audit.detect()

    rows = ctl.finding_rows(findings)
    labels = {row[0]: row[1] for row in rows}
    assert labels["Exact duplicates"] == "Yes"
    assert labels["Group leakage"] == "Yes"
    assert set(ctl.active_fixes(audit)) >= {"exact_duplicates", "group_leakage"}

    result = audit.quantify(n_boot=request.n_boot, n_repeats=request.n_repeats)
    head = ctl.headline(result)
    assert head["metric"] == "roc_auc"
    assert head["reproduced"] == "–"
    assert "[" in head["inflation"]

    shares = ctl.share_rows(result)
    assert {row[0] for row in shares} >= {"Exact duplicates", "Group leakage"}
    assert all(row[2].startswith("[") for row in shares)

    pairs = ctl.interaction_rows(result)
    assert any("×" in row[0] for row in pairs)

    names, values, lower, upper = ctl.chart_data(result)
    assert len(names) == len(values) == len(lower) == len(upper) == len(result.shapley)
    assert all(v >= 0 for v in lower + upper)
    assert math.isclose(sum(values), result.inflation, abs_tol=1e-9)


def test_flagged_proxies_listed_for_confirmation(tmp_path):
    request = ctl.AuditRequest(data_path=str(_write_case(tmp_path, proxy=True)), target="y",
                               split_column="split", group_col="pid", n_boot=0, n_repeats=0)
    audit = ctl.build_audit(request)
    audit.detect()
    assert "leaky_flag" in ctl.flagged_proxies(audit)
    assert "target_proxy" not in ctl.active_fixes(audit)
    audit.confirm_proxies(["leaky_flag"])
    assert "target_proxy" in ctl.active_fixes(audit)


@pytest.mark.parametrize("value, expected", [
    (-0.05, "Overlap"), (0.05, "Mask"), (0.001, "independent"), (float("nan"), "Could not"),
])
def test_describe_interaction(value, expected):
    assert expected in ctl.describe_interaction(value, inflation=0.2)


def test_formatting_handles_missing_values():
    assert ctl.fmt(None) == "–"
    assert ctl.fmt(float("nan")) == "–"
    assert ctl.fmt(0.1234, signed=True) == "+0.123"
    assert ctl.fmt_ci(None) == "–"
    assert ctl.fmt_ci((float("nan"), 0.1)) == "–"
    assert ctl.fmt_ci((-0.01, 0.02)) == "[-0.010, +0.020]"
    assert ctl.label("group_leakage") == "Group leakage"
    assert ctl.label("something_new") == "Something new"
