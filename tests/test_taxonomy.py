"""The leakage taxonomy table for the paper (WP6, step 6.3).

Kapoor & Narayanan's 8 leakage types, plus test-set reuse, against the seven tools of the comparison (leakr and
BORG have been run since WP10c).
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from compare import taxonomy  # noqa: E402
from compare.matrix import TOOLS  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "benchmarks" / "results" / "paper" / "comparison" / "comparison_runs.csv"


def runs(rows):
    """A small comparison table: (tool, planted, found) -> one 'ok' row each."""
    records = []
    for tool, planted, hit in rows:
        record = {"kind": "data", "tool": tool, "status": "ok", "planted": planted, f"found_{planted}": hit}
        records.append(record)
    return pd.DataFrame(records)


def test_the_table_has_the_nine_types_in_order():
    codes = [t.code for t in taxonomy.TYPES]
    assert codes == ["L1.1", "L1.2", "L1.3", "L1.4", "L2", "L3.1", "L3.2", "L3.3", "reuse"]
    assert taxonomy.TYPES[-1].outside_taxonomy and not any(t.outside_taxonomy for t in taxonomy.TYPES[:-1])


def test_every_tool_has_a_documented_cell_and_a_source_for_every_type():
    assert taxonomy.TOOLS == TOOLS and {"leakr", "borg"} <= set(TOOLS)
    for kind in taxonomy.TYPES:
        for tool in taxonomy.TOOLS:
            assert kind.documented[tool].strip(), (kind.code, tool)
    assert set(taxonomy.SOURCES) == set(taxonomy.TOOLS)


def test_observed_counts_keep_the_parts_of_a_type_apart():
    table = runs([("leakdeflator", "group", True), ("leakdeflator", "group", True),
                  ("leakdeflator", "hidden", False), ("deepchecks", "group", False),
                  ("leakdeflator", "dup", True), ("leakdeflator", "near", False)])
    rows = {r["code"]: r for r in taxonomy.build(table)}
    assert rows["L3.2"]["observed"]["leakdeflator"] == [("group column known", 2, 2), ("hidden group", 0, 1)]
    assert rows["L3.2"]["observed"]["deepchecks"] == [("group column known", 0, 1)]
    assert rows["L3.2"]["observed"]["yang"] is None          # nothing of this type was given to it
    assert rows["L1.4"]["observed"]["leakdeflator"] == [("", 1, 2)]   # one part: pooled


def test_every_tool_is_run_and_gets_numbers():
    assert taxonomy.DOCUMENTATION_ONLY == []
    table = runs([("leakr", "dup", True), ("borg", "group", True)])
    rows = {r["code"]: r for r in taxonomy.build(table)}
    assert rows["L1.4"]["observed"]["leakr"] == [("", 1, 1)]
    assert rows["L3.2"]["observed"]["borg"] == [("group column known", 1, 1)]
    assert "not run" not in taxonomy.to_markdown(taxonomy.build(table))


def test_types_without_planted_cases_say_so():
    rows = taxonomy.build(runs([("leakdeflator", "dup", True)]))
    for code in ("L1.1", "L3.3"):
        row = next(r for r in rows if r["code"] == code)
        assert all(value is None for value in row["observed"].values())


def test_markdown_and_latex_outputs():
    rows = taxonomy.build(runs([("leakdeflator", "dup", True), ("leakdeflator", "near", False)]))
    markdown = taxonomy.to_markdown(rows)
    assert markdown.count("\n| L") == 8 and "| Test-set reuse" in markdown
    assert "observed 1 of 2" in markdown
    latex = taxonomy.to_latex(rows)
    assert latex.startswith("\\begin{tabular}") and latex.rstrip().endswith("\\end{tabular}")
    assert latex.count("\\\\") >= 10                           # header + 9 rows
    for name in ("Kapoor", "leakr", "BORG", "lenient rule"):
        assert name in taxonomy.notes()


@pytest.mark.skipif(not RESULTS.exists(), reason="committed comparison results not present")
def test_the_committed_results_give_the_known_headline_rates():
    rows = taxonomy.build(pd.read_csv(RESULTS))
    by_code = {r["code"]: r for r in rows}
    [(_, hits, total)] = by_code["L1.4"]["observed"]["leakdeflator"]
    assert total >= 147 and hits == total                 # duplicates and near copies: all found
    assert by_code["reuse"]["observed"]["yang"] == [("", 3, 3)]
    assert by_code["L2"]["observed"]["leakdeflator"][0][2] == 108
    parts = dict((label, (h, n)) for label, h, n in by_code["L1.2"]["observed"]["leakdeflator"])
    assert parts["other preprocessing"] == (3, 3)         # seen by the script check, given the script (E2)
    borg = dict((label, (h, n)) for label, h, n in by_code["L3.2"]["observed"]["borg"])
    assert borg["group column known"] == (88, 88)         # BORG, given the group column (WP10c)
    assert by_code["L2"]["observed"]["leakr"] == [("", 0, 108)]   # leakr 0.1.0 ships no target-leakage check
