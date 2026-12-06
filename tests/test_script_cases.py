"""The scripts the script checks are developed and judged on: each one must be real code that runs."""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from compare import script_cases  # noqa: E402
from compare.script_cases import CASES, RULES, cases  # noqa: E402


def case_id(case) -> str:
    return f"{case.rule}-{case.variant}-{case.name}"


def test_every_rule_has_a_leaky_and_a_clean_script():
    assert RULES == [f"S{i}" for i in range(1, 17)]
    for rule in RULES:
        assert cases(rule, "leaky"), rule
    without_twin = [rule for rule in RULES if not cases(rule, "clean") + cases(rule, "hard")]
    assert without_twin == ["S5", "S8", "S14", "S15"]      # their clean twins are the clean scripts of S4, S1 and S9
    assert len({case_id(c) for c in CASES}) == len(CASES)


def test_the_paper_scripts_are_untouched():
    from compare import codegen
    assert len(codegen.all_scripts()) == 28


@pytest.mark.parametrize("case", CASES, ids=case_id)
def test_script_runs_and_gives_a_score(case, tmp_path):
    for package in case.needs:
        if importlib.util.find_spec(package) is None:
            pytest.skip(f"{package} not installed")
    script_cases.example_data().to_csv(tmp_path / "data.csv", index=False)
    (tmp_path / "script.py").write_text(case.text + '\nprint("SCORE", float(score))\n')
    run = subprocess.run([sys.executable, "-W", "ignore", "script.py"], cwd=tmp_path, capture_output=True, text=True,
                         timeout=120, env={**os.environ, "OMP_NUM_THREADS": "1"})
    assert run.returncode == 0, run.stderr[-600:]
    score = float(run.stdout.strip().rsplit(" ", 1)[-1])
    assert 0.0 <= score <= 1.0
