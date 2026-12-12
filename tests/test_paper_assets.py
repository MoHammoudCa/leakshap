"""The paper's tables and figures are built by one script from the committed results (WP6, step 6.6).

The numbers in the generated tables must equal the ones in the committed summaries, so the paper can never
quote a number the results do not contain.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

pytest.importorskip("matplotlib")

import paper_assets  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "benchmarks" / "results" / "paper"
JUDGED = RESULTS.parent / "detection"
pytestmark = pytest.mark.skipif(not (RESULTS / "leakbench_runs.csv").exists(), reason="paper results not present")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("assets")
    written = paper_assets.build(RESULTS, out)
    return out, written


def test_every_asset_is_written(built):
    out, written = built
    expected = {"T1_taxonomy.md", "T1_taxonomy.tex", "T2_comparison.md", "T2_comparison.tex",
                "T3_leakbench.md", "T3_leakbench.tex", "F3_detection.pdf", "F3_detection.png",
                "F4_oversampling_robustness.pdf", "F4_oversampling_robustness.png",
                "F5_recovery.pdf", "F5_recovery.png", "T4_new_leaks.md", "T4_new_leaks.tex", "README.md"}
    assert expected <= {p.name for p in written}
    for name in expected:
        assert (out / name).stat().st_size > 200, name


def test_leakbench_table_matches_the_summary(built):
    """T3 comes from the judged run (seeds 200 to 209), the one the paper quotes."""
    out, _ = built
    table = (out / "T3_leakbench.md").read_text(encoding="utf-8")
    summary = (JUDGED / "leakbench_summary.md").read_text(encoding="utf-8")
    for line in ("| exact_duplicates | 100% (390 runs) | 0% (590 runs) |", "| target_proxy | 78% (360 runs) | 0% (620 runs) |"):
        assert line in summary
    assert "| Exact duplicates | 100% (390) | 0% (590) |" in table
    assert "| Target proxy | 78% (360) | 0% (620) |" in table
    # The recovery headline quoted in the report: 97.2% when every leak is found, 89.4% over all runs.
    assert "| Every planted leak detected | 762 | 0.002 | 97.2% |" in table
    assert "| All runs with a planted leak | 880 | 0.004 | 89.4% |" in table


def test_the_new_leaks_table_comes_from_their_judged_run(built):
    out, _ = built
    table = (out / "T4_new_leaks.md").read_text(encoding="utf-8")
    assert "| ID leakage | 67% (300) | 77% (100) |" in table              # all ten datasets since E2
    assert "| Target encoding | 100% (300) | 100% (100) |" in table


def test_comparison_table_matches_the_summary(built):
    out, _ = built
    table = (out / "T2_comparison.md").read_text(encoding="utf-8")
    summary = (RESULTS / "comparison" / "comparison_summary.md").read_text(encoding="utf-8")
    assert "| dup | 100% (117), any alarm 100% (117) | 62% (117)" in summary
    assert "| Exact copies | 100% (117) | 62% (117) | – | – | 100% (117) |" in table
    assert "| Nothing planted: false alarm | 20% (30) | 60% (30) | – | – | 60% (30) |" in table
    assert "| Target proxy (strict rule) | 79% (108) | 42% (108) | – | – | 8% (108) | 0% (108) | 0% (108) |" in table
    assert "| Script: test set reused | 100% (3) | 0% (3) | 100% (3) | 100% (3) |" in table   # LeakDeflator reads the script
    assert "lenient" in table                         # the proxy rule is named (WP6 plan v4)


def test_the_index_names_each_asset_and_its_source(built):
    out, _ = built
    index = (out / "README.md").read_text(encoding="utf-8")
    for name in ("T1_taxonomy", "T2_comparison", "T3_leakbench", "F3_detection", "F4_oversampling_robustness",
                 "F5_recovery"):
        assert name in index
    assert "python benchmarks/paper_assets.py" in index


def test_the_script_table_is_read_from_a_script_comparison(tmp_path):
    second_run = RESULTS.parent / "script_checks" / "second_run"
    markdown, latex = paper_assets.table_script_checks(second_run)
    lines = [line for line in markdown.splitlines() if line.startswith("|")]
    assert lines[0].startswith("| Level | Tool |") and "\\begin{tabular}" in latex
    assert sum("| Found level | leakdeflator |" in line for line in lines) == 1
    assert sum("| Found or possible | leakdeflator |" in line for line in lines) == 1
    assert not any("| Tool |" in line for line in lines[1:])
    written = paper_assets.build(RESULTS, tmp_path, script_checks=second_run)
    assert {"T5_script_checks.md", "T5_script_checks.tex"} <= {p.name for p in written}
