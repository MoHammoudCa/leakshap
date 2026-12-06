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
    assert len(ours) == len(script_cases.CASES) == 96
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


# ---- the second outside set: Yang et al.'s 100 hand-labelled notebooks

def notebook(code: str) -> str:
    import json

    return json.dumps({"cells": [{"cell_type": "code", "source": code.splitlines(keepends=True)}],
                       "metadata": {}, "nbformat": 4, "nbformat_minor": 5})


def crawler_clone(folder: Path) -> Path:
    """A stand-in for github.com/malusamayo/GitHubAPI-Crawler with three notebooks."""
    import zipfile

    materials = folder / "evaluation_materials"
    materials.mkdir(parents=True)
    (materials / "ground-truth.csv").write_text(
        "nb,model,pre,overlap,multi,\n"
        "GitHub-data/notebooks/2021-09-05/nb_1.py,Y,Y (StandardScaler),N,N,,TRUE,\n"
        "GitHub-data/notebooks/2021-09-05/nb_2.py,Y,N,N,N,,FALSE,\n"
        "GitHub-data/notebooks/2021-09-07/nb_3.py,N,,,,,,\n", encoding="utf-8")
    (materials / "analysis-result.csv").write_text(
        ",nb,msg,model,pre,overlap,multi\n"
        "0,GitHub-data/notebooks/2021-09-05/nb_1.py,Success!,True,True,False,False\n"
        "1,GitHub-data/notebooks/2021-09-05/nb_2.py,Success!,True,False,False,True\n", encoding="utf-8")
    with zipfile.ZipFile(materials / "sample-notebooks.zip", "w") as archive:
        archive.writestr("sample_notebooks/2021-09-05-nb_1.ipynb", notebook(script_cases.cases("S1", "leaky")[0].text))
        archive.writestr("sample_notebooks/2021-09-05-nb_1.html", "<html>their results</html>")
        archive.writestr("sample_notebooks/2021-09-05-nb_2.ipynb", notebook(script_cases.cases("S1", "clean")[0].text))
        archive.writestr("sample_notebooks/2021-09-07-nb_3.ipynb", notebook("print 'python 2'\n"))
    return folder


def test_the_hand_labels_of_the_sample_are_read(tmp_path):
    assert compare.sample_name("GitHub-data/notebooks/2021-09-05/nb_1244.py") == "2021-09-05-nb_1244"
    labels = compare.sample_labels(crawler_clone(tmp_path))
    assert labels["2021-09-05-nb_1"] == {"preprocessing": True, "overlap": False, "multi": False}
    assert labels["2021-09-07-nb_3"] == {"preprocessing": False, "overlap": False, "multi": False}     # no model


def test_the_sample_is_run_as_python_files_and_summarised(tmp_path):
    clone = crawler_clone(tmp_path / "crawler")
    scripts = compare.sample_scripts(clone, tmp_path / "scripts")
    assert [s["name"] for s in scripts] == ["2021-09-05-nb_1", "2021-09-05-nb_2", "2021-09-07-nb_3"]
    assert [s["unreadable"] for s in scripts] == [False, False, True]
    assert not list((tmp_path / "scripts").rglob("*.html"))            # their own results are not unpacked

    runs = compare.run_all(scripts, ["leakdeflator"], tmp_path / "raw", jobs=1)
    runs = pd.concat([runs, compare.reported_by_yang(clone, scripts)], ignore_index=True)
    ours = runs[runs["tool"] == "leakdeflator"].set_index("name")
    assert ours.loc["2021-09-05-nb_1", "says_preprocessing"] and not ours.loc["2021-09-05-nb_2", "says_preprocessing"]
    assert ours.loc["2021-09-07-nb_3", "failed"] and not ours.loc["2021-09-07-nb_3", "says_preprocessing"]
    theirs = runs[runs["tool"] == compare.REPORTED].set_index("name")
    assert theirs.loc["2021-09-05-nb_2", "says_multi"] and theirs.loc["2021-09-07-nb_3", "failed"]

    text = compare.summarise(runs, ["leakdeflator"])
    assert "## The 100 notebooks Yang et al. labelled by hand" in text
    assert "| leakdeflator | 1 of 1 | 0 of 2 | 0 of 0 | 0 of 3 | 0 of 0 | 0 of 3 | 1 |" in text
    assert f"| {compare.REPORTED} | 1 of 1 | 0 of 2 | 0 of 0 | 0 of 3 | 0 of 0 | 1 of 3 | 1 |" in text


def test_the_reader_of_the_first_run_is_a_tool_of_its_own(tmp_path, monkeypatch):
    monkeypatch.setenv("LEAKBENCH_SCRIPT_TOOLS", str(tmp_path))
    assert not script_tools.installed(script_tools.FIRST_RUN)
    package = tmp_path / script_tools.FIRST_RUN / "script_first_run"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("def check(path):\n    return []\n")
    assert script_tools.installed(script_tools.FIRST_RUN)
    assert script_tools.flags(script_tools.FIRST_RUN, tmp_path / "x.py") == []
