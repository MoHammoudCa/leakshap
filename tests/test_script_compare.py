"""The comparison of the script check with the other script tools: the mapping of their findings onto our
rules, the reading of Yang et al.'s labels, and the summary. The other tools are not installed in CI, so the
runner is tested with LeakDeflator alone and with recorded findings."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import run_script_compare as compare  # noqa: E402
from compare import script_cases, script_tools  # noqa: E402
from compare.script_tools import OVERLAP, PREPROCESSING, Flag, names  # noqa: E402

YANG_TESTS = '''
def template(test_file, taintMethods):
    pass

def test_one():
    template("leaky.py", ["LogisticRegression.fit"])

def test_two():
    template("clean.py", [])
'''


def yang_clone(folder: Path, kinds=("preprocessing", "overlap")) -> Path:
    (folder / "tests" / "inputs").mkdir(parents=True)
    for kind in kinds:
        (folder / "tests" / f"test_{kind}.py").write_text(YANG_TESTS, encoding="utf-8")
    leaky = script_cases.cases("S1", "leaky")[0].text
    clean = script_cases.cases("S1", "clean")[0].text
    (folder / "tests" / "inputs" / "leaky.py").write_text(leaky, encoding="utf-8")
    (folder / "tests" / "inputs" / "clean.py").write_text(clean, encoding="utf-8")
    return folder


def test_a_finding_counts_only_at_the_level_asked_for():
    found = [Flag(frozenset({"S1", "S2"}), "possible", "X1"), Flag(frozenset({"S13"}), "found", "X2")]
    assert not names(found, {"S1"})
    assert names(found, {"S1"}, "any")
    assert names(found, {"S13"})
    assert not names(found, {"S4"}, "any")


def test_every_mapped_rule_exists():
    rules = {f"S{i}" for i in range(1, 17)}
    tables = [script_tools.MLGUARD, script_tools.WALDEAN, script_tools.DEMYST, script_tools.REPROGUARD]
    for table in tables:
        for mapped in table.values():
            assert set(mapped) <= rules
    assert PREPROCESSING <= rules and OVERLAP <= rules and not PREPROCESSING & OVERLAP


def test_a_tool_that_is_not_installed_is_left_out(tmp_path, monkeypatch):
    monkeypatch.setenv("LEAKBENCH_SCRIPT_TOOLS", str(tmp_path))
    assert script_tools.installed("leakdeflator")
    assert not script_tools.installed("mlguard-lint")
    (tmp_path / "venv-mlguard-lint" / "bin").mkdir(parents=True)
    (tmp_path / "venv-mlguard-lint" / "bin" / "python").write_text("")
    assert script_tools.installed("mlguard-lint")


def test_a_tool_that_breaks_counts_as_failed(tmp_path, monkeypatch):
    monkeypatch.setitem(script_tools.TOOLS, "broken", lambda path: 1 / 0)
    assert script_tools.flags("broken", tmp_path / "x.py") is None


def test_output_after_a_warning_line_is_still_read():
    assert script_tools.json_part('warning: something\n[{"rule_id": "MLG001"}]') == [{"rule_id": "MLG001"}]
    assert script_tools.json_part("no findings") is None


def test_the_scripts_are_the_development_set_and_the_papers(tmp_path):
    scripts = compare.our_scripts(tmp_path)
    ours = [s for s in scripts if s["set"] == "ours"]
    paper = [s for s in scripts if s["set"] == "paper"]
    assert len(ours) == len(script_cases.CASES) == 84
    assert len(paper) == 26 and sum(s["leaky"] for s in paper) == 13
    assert not any("duplicates" in s["name"] for s in paper)       # that leak is in the data, not in the code


def test_yangs_labels_are_read_from_their_tests(tmp_path):
    labels = compare.yang_labels(yang_clone(tmp_path))
    assert labels == {"leaky.py": {"preprocessing": True, "overlap": True},
                      "clean.py": {"preprocessing": False, "overlap": False}}
    names_ = [s["name"] for s in compare.yang_scripts(tmp_path)]
    assert names_ == ["clean", "leaky"]


def test_a_run_with_leakdeflator_alone(tmp_path):
    scripts = [s for s in compare.our_scripts(tmp_path / "scripts") if s["rule"] == "S1"]
    scripts += compare.yang_scripts(yang_clone(tmp_path / "yang"))
    runs = compare.run_all(scripts, ["leakdeflator"], tmp_path / "raw", jobs=1)
    ours = runs[runs["set"] == "ours"]
    leaky = ours[ours["leaky"].astype(bool) & (ours["level"] == "found")]
    assert leaky["named"].all() and not runs["failed"].any()
    yang = runs[runs["set"] == "yang"].set_index("name")
    assert yang.loc["leaky", "says_preprocessing"] and not yang.loc["clean", "says_preprocessing"]

    again = compare.run_all(scripts, ["leakdeflator"], tmp_path / "raw", jobs=1)     # read back from the saved outputs
    pd.testing.assert_frame_equal(runs, again)

    text = compare.summarise(runs, ["leakdeflator"])
    # the leak is a scaler fitted before the split: a preprocessing leak, and no overlap leak
    assert "| leakdeflator | 1 of 1 | 0 of 1 | 0 of 1 | 0 of 1 | 0 |" in text
    assert "## Yang et al.'s test files" in text
