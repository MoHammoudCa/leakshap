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

    bars = ctl.share_bars(result)
    assert [bar.name for bar in bars] == [row[0] for row in shares]          # largest first, like the table
    assert math.isclose(sum(bar.part for bar in bars), 1.0, abs_tol=1e-9)
    assert bars[0].kind == "main" and all(bar.interval and " to " in bar.interval for bar in bars)
    assert all(bar.note.startswith("Fixed on its own: ") for bar in bars)

    assert ctl.answer_title(result) == ("With the leaks fixed, the score drops to ", ctl.fmt(result.corrected))
    assert ctl.answer_lead(result) == (f"The model looked like ROC AUC {ctl.fmt(result.leaky)}. The leaks made the "
                                       f"score look {ctl.fmt(abs(result.inflation))} better than it is.")
    tiles = ctl.score_tiles(result)
    assert [(t.kind, t.label, t.value) for t in tiles] == [
        ("leaky", "Looked like", ctl.fmt(result.leaky)), ("corrected", "With the leaks fixed", ctl.fmt(result.corrected)),
        ("inflation", "Difference", ctl.fmt(result.inflation, True))]
    assert all(" to " in t.interval for t in tiles)
    facts = dict(ctl.result_facts(result))
    assert facts["Metric"] == "ROC AUC" and "Intervals" in facts and "No-skill score" in facts
    assert "Reported (paper)" not in facts and "Reproduced from the predictions file" not in facts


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


def finding(leak, detected=False, n=0, message=""):
    from leakdeflator.core.detectors import Finding

    return Finding(leak, detected, n, 0.0, message, {})


FOUND = [
    finding("near_duplicates", message="No test row is a near copy of a training row."),
    finding("target_proxy", True, 1, "1 feature(s) predict the target almost on their own: 'total'."),
    finding("temporal_leakage", message="Skipped: no time column was chosen."),
    finding("group_leakage", True, 1199, "42 groups of 'subject#' appear in both splits."),
    finding("oversampling", message="Not checked: oversampling only applies to classification."),
    finding("batch_confounding", True, 2, "Train and test have different mixes of 'site'."),
    finding("exact_duplicates", message="No test row is an exact copy of a training row."),
]


def test_each_leak_found_becomes_a_card():
    cards = ctl.finding_cards(FOUND)
    assert [card.leak for card in cards] == ["group_leakage", "target_proxy", "batch_confounding"]   # order of the fixes
    group, proxy, batch = cards
    assert (group.name, group.tag, group.count, group.unit) == ("Group leakage", "Found", "1,199", "test rows")
    assert group.sentence == "42 groups of 'subject#' appear in both splits."
    assert (proxy.count, proxy.unit) == ("1", "feature")
    assert (batch.tag, batch.count, batch.unit) == ("Reported", "2", "values only in test")   # reported, never fixed


def test_checks_that_found_nothing_are_clean_or_were_not_run():
    assert [name for name, _ in ctl.clean_checks(FOUND)] == ["Near-duplicates", "Exact duplicates"]
    assert ctl.skipped_checks(FOUND) == [
        ("Temporal leakage", "Skipped: no time column was chosen."),
        ("Oversampling before the split", "Not checked: oversampling only applies to classification.")]


@pytest.mark.parametrize("findings, count, title, lead", [
    (FOUND, 1, "We found 1 leak and 1 column to check", "Look at them below"),   # batch: reported; proxy: to check
    (FOUND[:3], 0, "We found no leak, and 1 column to check", "look clean"),
    (FOUND[:1], 0, "We found no leak", "found nothing"),
])
def test_the_title_of_the_findings_counts_the_leaks(findings, count, title, lead):
    head, line = ctl.findings_title(findings)
    assert head == title and lead in line
    assert ctl.leak_count(findings) == count


def test_names_are_joined_like_a_sentence():
    assert ctl.join_names([]) == ""
    assert ctl.join_names(["Group leakage"]) == "Group leakage"
    assert ctl.join_names(["Group leakage", "Target proxies"]) == "Group leakage and target proxies"
    assert ctl.join_names(["ID leakage", "Group leakage", "Near-duplicates"]) == (
        "ID leakage, group leakage and near-duplicates")


def test_what_happens_next_follows_the_ticked_columns(tmp_path):
    request = ctl.AuditRequest(data_path=str(_write_case(tmp_path, proxy=True)), target="y",
                               split_column="split", group_col="pid", n_boot=0, n_repeats=0)
    audit = ctl.build_audit(request)
    audit.detect()
    head, names, text = ctl.next_step(audit, [])
    assert head == "2 leaks to fix" and names == "Group leakage and exact duplicates"
    assert "4 combinations" in text and "Tick a column on the left" in text
    head, names, text = ctl.next_step(audit, ["leaky_flag"])
    assert head == "3 leaks to fix" and "target proxies" in names
    assert "8 combinations" in text and "Tick a column on the left" not in text


def test_metric_names_read_like_words():
    assert ctl.metric_name("r2") == "R²" and ctl.metric_name("roc_auc") == "ROC AUC"
    assert ctl.metric_name("something_else") == "something_else"


def test_a_result_with_nothing_fixed_says_so(tmp_path):
    rng = np.random.default_rng(5)
    data = pd.DataFrame({"a": rng.normal(size=240), "b": rng.normal(size=240)})
    data["y"] = (data["a"] + data["b"] + 2 * rng.normal(size=240) > 0).astype(int)
    data["split"] = np.where(rng.uniform(size=240) < 0.75, "train", "test")
    data.to_csv(tmp_path / "clean.csv", index=False)
    request = ctl.AuditRequest(data_path=str(tmp_path / "clean.csv"), target="y", split_column="split",
                               n_boot=0, n_repeats=0)
    audit = ctl.build_audit(request)
    findings = audit.detect()
    assert ctl.finding_cards(findings) == [] and ctl.findings_title(findings)[0] == "We found no leak"
    assert ctl.next_step(audit, [])[0] == "Nothing to fix"

    result = audit.quantify(n_boot=0, n_repeats=0)
    assert ctl.answer_title(result) == ("Nothing in the data needed fixing", "")
    assert ctl.findings_title(findings, in_script=2)[0] == "We found no leak in the data"
    assert ctl.answer_lead(result).startswith("The model scores ROC AUC ")
    assert ctl.share_bars(result) == []
    assert all(tile.interval == "" for tile in ctl.score_tiles(result))       # no bootstrap was asked for
