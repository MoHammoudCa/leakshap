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
                "F5_recovery.pdf", "F5_recovery.png", "README.md"}
    assert expected <= {p.name for p in written}
    for name in expected:
        assert (out / name).stat().st_size > 200, name


def test_leakbench_table_matches_the_summary(built):
    out, _ = built
    table = (out / "T3_leakbench.md").read_text(encoding="utf-8")
    summary = (RESULTS / "leakbench_summary.md").read_text(encoding="utf-8")
    for line in ("| exact_duplicates | 100% (390 runs) | 0% (590 runs) |", "| target_proxy | 70% (360 runs) | 0% (620 runs) |"):
        assert line in summary
    assert "| Exact duplicates | 100% (390) | 0% (590) |" in table
    assert "| Target proxy | 70% (360) | 0% (620) |" in table
    # The recovery headline quoted in the plans and the status report.
    assert "| Every planted leak detected | 738 | 0.002 | 93.5% | 86.6% |" in table
    assert "| All runs with a planted leak | 880 | 0.005 | 84.0% | 78.3% |" in table


def test_comparison_table_matches_the_summary(built):
    out, _ = built
    table = (out / "T2_comparison.md").read_text(encoding="utf-8")
    summary = (RESULTS / "comparison" / "comparison_summary.md").read_text(encoding="utf-8")
    assert "| dup | 100% (117), any alarm 100% (117) | 62% (117)" in summary
    assert "| Exact copies | 100% (117) | 62% (117) | – | – | 100% (117) |" in table
    assert "| Nothing planted: false alarm | 20% (30) | 67% (30) | – | – | 60% (30) |" in table
    assert "lenient" in table                         # the proxy rule is named (WP6 plan v4)


def test_the_index_names_each_asset_and_its_source(built):
    out, _ = built
    index = (out / "README.md").read_text(encoding="utf-8")
    for name in ("T1_taxonomy", "T2_comparison", "T3_leakbench", "F3_detection", "F4_oversampling_robustness",
                 "F5_recovery"):
        assert name in index
    assert "python benchmarks/paper_assets.py" in index
