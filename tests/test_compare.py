"""The tool comparison (WP4b, WP10c): script generation, the adapters' reading of recorded tool outputs, the
runner without the tools installed, adding tools to committed results, and the report.

The six tools are not installed in CI. Their outputs here were recorded from real runs (tests/fixtures/compare):
Deepchecks 0.19.1, Yang et al. at a7d038b, bioLeak 0.4.1, leakr 0.1.0 and BORG 0.3.1.
"""
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from compare import codegen  # noqa: E402
from compare.categories import ACCEPTED, CATEGORIES, found  # noqa: E402
from compare.matrix import ROWS, TOOLS  # noqa: E402
from compare.report import summarise  # noqa: E402
from compare.run import (CONFIGS, SCRIPT_RULES, check_kept, merge, run_comparison, run_leakdeflator,  # noqa: E402
                         run_task, script_categories, strict_proxy, tasks)
from compare.cases import code_case, data_case  # noqa: E402
from compare.tools import bioleak, borg_, deepchecks_, leakr_, yang  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures" / "compare"
BUILTIN_SCRIPTS = [s for s in codegen.all_scripts() if s.dataset in ("breast_cancer", "synthetic", "diabetes")]
HAS_IMBLEARN = importlib.util.find_spec("imblearn") is not None
TOOL_VARIABLES = ["LEAKBENCH_DEEPCHECKS_PYTHON", "LEAKBENCH_YANG_DIR", "LEAKBENCH_YANG_PYTHON",
                  "LEAKBENCH_LEAKAGEDETECTOR", "LEAKBENCH_RSCRIPT", "LEAKBENCH_SOUFFLE"]


@pytest.fixture
def no_tools(monkeypatch):
    for name in TOOL_VARIABLES:
        monkeypatch.delenv(name, raising=False)


def test_every_planted_leak_has_accepted_categories():
    for leak, categories in ACCEPTED.items():
        assert categories and categories <= set(CATEGORIES), leak
    assert found(["dup", "proxy"], {"overlap"}) == {"dup": True, "proxy": False}
    assert found([], {"overlap"}) == {}


@pytest.mark.parametrize("item", BUILTIN_SCRIPTS, ids=lambda s: s.name)
def test_generated_scripts_are_valid_python(item):
    compile(item.text, item.name, "exec")
    compile(item.runnable, item.name, "exec")
    assert item.text.startswith("import pandas as pd") and 'pd.read_csv("data.csv")' in item.text
    assert item.runnable.startswith(item.text)


def test_leaky_and_clean_scripts_differ_only_where_the_leak_is():
    for scenario in codegen.BODIES:
        name = codegen.DATASETS[scenario][0]
        leaky, clean = codegen.script(scenario, name, "leaky"), codegen.script(scenario, name, "clean")
        if scenario == "duplicates_code":
            assert leaky.text == clean.text           # the leak is in the data, not in the code
        else:
            assert leaky.text != clean.text
            assert leaky.text.splitlines()[-3:] == clean.text.splitlines()[-3:]   # same model and score


@pytest.mark.parametrize("scenario", ["preprocessing_code", "selection_code", "multi_test_code",
                                      pytest.param("oversampling_code", marks=pytest.mark.skipif(
                                          not HAS_IMBLEARN, reason="imbalanced-learn not installed"))])
def test_runnable_scripts_save_the_rows_they_used(tmp_path, scenario):
    case = codegen.write(codegen.script(scenario, "synthetic", "leaky"), tmp_path)
    subprocess.run([sys.executable, "-W", "ignore", "run_script.py"], cwd=case, check=True, capture_output=True)
    evaluated = pd.read_csv(case / "evaluated.csv")
    assert set(evaluated["__split__"]) == {"train", "test"} and "y" in evaluated
    assert 0 <= json.loads((case / "score.json").read_text())["score"] <= 1


def test_notebook_holds_the_script():
    item = codegen.script("preprocessing_code", "synthetic", "leaky")
    notebook = json.loads(codegen.notebook(item.text))
    assert notebook["nbformat"] == 4
    assert "".join("".join(c["source"]) + "\n\n" for c in notebook["cells"]).strip() == item.text.strip()


@pytest.mark.parametrize("folder, expected", [
    ("yang_preprocessing_code__synthetic__leaky", {"preprocessing"}),
    ("yang_oversampling_code__synthetic__leaky", {"overlap"}),
    ("yang_multi_test", {"multi_test"}),
    ("yang_preprocessing_code__synthetic__clean", set()),
])
def test_yang_counts_are_read_like_its_own_summary(folder, expected):
    assert yang.categories(yang.read_counts(FIXTURES / folder)) == expected


def test_deepchecks_conditions_map_to_categories():
    dup = json.loads((FIXTURES / "deepchecks_dup.json").read_text())
    clean = json.loads((FIXTURES / "deepchecks_clean.json").read_text())
    assert "TrainTestSamplesMix" in deepchecks_.fired(dup) and "overlap" in deepchecks_.categories(dup)
    assert "TrainTestSamplesMix" not in deepchecks_.fired(clean)
    assert set(deepchecks_.CATEGORY.values()) <= set(CATEGORIES)


def test_bioleak_findings_map_to_categories():
    assert bioleak.categories(json.loads((FIXTURES / "bioleak_dup.json").read_text())) == {"overlap"}
    assert bioleak.categories(json.loads((FIXTURES / "bioleak_clean.json").read_text())) == set()
    assert "proxy" in bioleak.categories(json.loads((FIXTURES / "bioleak_proxy.json").read_text()))


def fixture(name: str) -> dict:
    return json.loads((FIXTURES / f"{name}.json").read_text())


def test_leakr_findings_map_to_categories():
    assert leakr_.categories(fixture("leakr_dup")) == {"overlap"}
    assert leakr_.categories(fixture("leakr_time")) == {"time"}
    assert leakr_.categories(fixture("leakr_clean")) == set()
    # leakr 0.1.0 formats training and test rows separately before hashing them, so with a text column the
    # planted copies (wine, 50 rows) hash differently and are not found: recorded as leakr reports it
    assert leakr_.categories(fixture("leakr_text_column")) == set()
    for name in ("leakr_dup", "leakr_time", "leakr_clean"):
        assert fixture(name)["audit_detectors_run"] == []        # leakr_audit() runs no detector in 0.1.0


def test_borg_findings_map_to_categories():
    assert borg_.categories(fixture("borg_dup")) == {"overlap"}
    assert borg_.categories(fixture("borg_group")) == {"group"}          # BORG stops: a hard violation
    assert borg_.categories(fixture("borg_time")) == {"time"}
    assert borg_.categories(fixture("borg_clean")) == set()
    assert borg_.categories({"risks": [{"type": "target_leakage_proxy"}, {"type": "feature_engineering_lag"},
                                       {"type": "spatial_proximity"}]}) == {"proxy", "preprocessing", "other"}
    assert borg_.categories({"hard_violation": "BORG HARD VIOLATION: something new"}) == {"other"}


def test_the_strict_proxy_rule_needs_the_planted_column_by_name():
    assert strict_proxy({"status": "ok", "proxy_columns": ["proxy", "f3"]}) is True
    assert strict_proxy({"status": "ok", "proxy_columns": ["f3"]}) is False      # a genuine column: lenient only
    assert strict_proxy({"status": "ok", "proxy_columns": None}) is None         # the tool does not name columns
    assert strict_proxy({"status": "error"}) is None
    report = {"results": [{"check": "FeatureLabelCorrelation", "on": "train", "conditions": [{"passed": False}],
                           "value": {"proxy": 0.93, "f1": 0.12}},
                          {"check": "FeatureLabelCorrelation", "on": "test", "conditions": [{"passed": True}],
                           "value": {"f2": 0.85}}]}
    assert deepchecks_.proxy_columns(report) == ["proxy"]
    assert deepchecks_.proxy_columns(fixture("deepchecks_dup")) is None             # recorded before the values were
    assert borg_.proxy_columns({"risks": [{"type": "target_leakage_proxy", "source_object": "data.frame$proxy"},
                                          {"type": "duplicate_rows", "source_object": "data.frame"}]}) == ["proxy"]


def test_the_script_check_rules_map_to_the_comparison_categories():
    assert set(SCRIPT_RULES.values()) <= set(CATEGORIES)
    assert script_categories(["S1", "S2"]) == {"preprocessing"}
    assert script_categories(["S11", "S10"]) == {"multi_test", "other"}


def test_leakdeflator_reads_the_script_of_a_script_case(tmp_path):
    case, meta = code_case(tmp_path, codegen.script("preprocessing_code", "synthetic", "leaky"))
    result = run_leakdeflator(case, meta)
    assert "S1" in result["script_rules"] and "preprocessing" in result["reported"]
    clean, meta = code_case(tmp_path, codegen.script("preprocessing_code", "synthetic", "clean"))
    assert run_leakdeflator(clean, meta)["script_rules"] == []


def test_leakdeflator_names_the_proxy_it_flags(tmp_path):
    case, meta = data_case(tmp_path / "case", "synthetic", {"proxy": "high"}, seed=0)
    result = run_leakdeflator(case, meta)
    assert "proxy" in result["proxy_columns"] and strict_proxy(result) is True


def test_adding_tools_keeps_the_other_rows_byte_for_byte(tmp_path):
    old = pd.DataFrame([{"kind": "data", "tool": "leakdeflator", "status": "ok", "reported": "overlap",
                         "found_dup": True, "seconds": 1.25},
                        {"kind": "data", "tool": "bioleak", "status": "ok", "reported": None, "found_dup": False,
                         "seconds": 3.5}])
    path = tmp_path / "comparison_runs.csv"
    old.to_csv(path, index=False)
    text = path.read_text()
    old = pd.read_csv(path)                    # as the run reads the committed file
    added = pd.DataFrame([{"kind": "data", "tool": "borg", "status": "ok", "reported": "overlap", "found_dup": True,
                           "seconds": 0.01}])
    merge(old, added, ["borg"]).to_csv(path, index=False)
    check_kept(path, old, ["borg"], text)
    assert path.read_text().startswith(text)
    pd.DataFrame([{**old.iloc[0].to_dict(), "seconds": 9.0}, added.iloc[0].to_dict()]).to_csv(path, index=False)
    with pytest.raises(RuntimeError):
        check_kept(path, old, ["borg"], text)


def test_only_data_tools_can_be_added(tmp_path):
    with pytest.raises(ValueError, match="data tools only"):
        run_comparison("quick", out=tmp_path, only=["yang"])


def test_leakdeflator_finds_planted_copies(tmp_path):
    case, meta = data_case(tmp_path / "case", "synthetic", {"dup": "high"}, seed=0)
    result = run_leakdeflator(case, meta)
    assert "overlap" in result["reported"] and "exact_duplicates" in result["findings"]
    assert set(pd.read_csv(case / "data.csv")["__split__"]) == {"train", "test"}


def test_missing_tools_are_recorded_not_fatal(tmp_path, no_tools):
    for tool in (deepchecks_, bioleak, leakr_, borg_):
        assert tool.available()[0] is False and "not installed" in tool.available()[1]
    assert yang.StaticTool("yang").available()[0] is False
    _, rows = run_task(("data", "synthetic", "dup:high", 0), tmp_path, "fixed", delta=False)
    status = {r["tool"]: r["status"] for r in rows}
    assert status["leakdeflator"] == "ok"
    for tool in ("deepchecks", "bioleak", "leakr", "borg"):
        assert status[tool].startswith("not installed")
    assert next(r for r in rows if r["tool"] == "leakdeflator")["found_dup"] is True
    assert all(len(json.loads(r["detail"])["case_sha256"]) == 64 for r in rows)
    _, only = run_task(("data", "synthetic", "dup:high", 0), tmp_path, "fixed", delta=False, only=["borg"])
    assert [r["tool"] for r in only] == ["borg"]


def test_configurations_list_every_case():
    # the paper configuration on the built-in datasets only (the UCI files are not in CI)
    paper = tasks({**CONFIGS["paper"], "datasets": ["synthetic", "diabetes"]})
    assert len([t for t in paper if t[0] == "code"]) == len(codegen.all_scripts())
    assert {t[3] for t in paper if t[0] == "data"} == {0, 1, 2}
    assert len(set(map(tuple, paper))) == len(paper)
    assert codegen.TASKS.keys() >= {n for names in codegen.DATASETS.values() for n in names}


def test_report_has_every_section(tmp_path, no_tools):
    rows = []
    for task in [("data", "synthetic", "clean", 0), ("data", "synthetic", "dup:high", 0)]:
        rows += run_task(task, tmp_path, "fixed", delta=False)[1]
    text = summarise(pd.DataFrame(rows), {"tools": {}, "bioleak_permutations": "fixed", "minutes": 0.1, "jobs": 1})
    for heading in ("Capability matrix", "Planted data", "false alarms"):
        assert heading in text
    assert len(ROWS) >= 10 and len(TOOLS) == 7
    for _, _, documented in ROWS:
        assert set(documented) == set(TOOLS)


@pytest.mark.skipif(shutil.which("souffle") is None and not __import__("os").environ.get("LEAKBENCH_YANG_DIR"),
                    reason="Yang et al.'s tool is not installed")
def test_yang_tool_runs_when_installed(tmp_path):
    case = codegen.write(codegen.script("preprocessing_code", "synthetic", "leaky"), tmp_path)
    result = yang.StaticTool("yang").run(case / "script.py")
    assert result["status"] == "ok" and result["reported"] == ["preprocessing"]


def test_code_tools_read_imports_with_the_analysis_python(monkeypatch, tmp_path):
    python = tmp_path / "y38" / "bin" / "python"
    monkeypatch.setenv("LEAKBENCH_YANG_DIR", str(tmp_path))
    monkeypatch.setenv("LEAKBENCH_YANG_PYTHON", str(python))
    monkeypatch.setenv("LEAKBENCH_LEAKAGEDETECTOR", str(tmp_path / "main"))
    for name in ("yang", "leakagedetector"):
        _, env, _ = yang.StaticTool(name).command(tmp_path / "s.py")
        assert env["PATH"].split(__import__("os").pathsep)[0] == str(python.parent)


@pytest.mark.skipif(not __import__("os").environ.get("LEAKBENCH_YANG_DIR"), reason="Yang et al.'s tool is not installed")
def test_yang_sees_the_overlap_of_oversampling_before_the_split(tmp_path):
    case = codegen.write(codegen.script("oversampling_code", "synthetic", "leaky"), tmp_path)
    assert yang.StaticTool("yang").run(case / "script.py")["reported"] == ["overlap"]
