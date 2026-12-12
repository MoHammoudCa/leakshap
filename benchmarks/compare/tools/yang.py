"""Adapter for Yang et al.'s static analysis (ASE 2022) and for LeakageDetector 2.0, which runs the same analysis.

Both read a Python script and write their findings as tab-separated fact files in `<script>-fact/`. The counts
are taken exactly as the tool's own HTML summary takes them (`src/render.py`, `gen_summary`):

- preprocessing leakage: distinct `testInvo` in `Telemetry_PreProcessingLeak.csv`
- overlap leakage: distinct `invo` in `FinalOverlapLeak.csv`
- multi-test leakage: rows of `FinalNoTestDataWithMultiUse.csv`

Configuration (environment variables):
    LEAKBENCH_YANG_DIR       the cloned repository (commit a7d038b), with its Pyright fork built
    LEAKBENCH_YANG_PYTHON    its Python 3.8 interpreter
    LEAKBENCH_SOUFFLE        folder holding the `souffle` program
    LEAKBENCH_LEAKAGEDETECTOR  LeakageDetector's pre-built analysis program (`main`)

Both tools infer types with their Pyright fork, which resolves a script's imports with the `python` found on PATH.
If that Python lacks the script's libraries (imbalanced-learn, scikit-learn), a call such as `fit_resample` has no
known type and its overlap leak is not seen. So both run with the folder of LEAKBENCH_YANG_PYTHON (whose environment
has Yang et al.'s requirements) first on PATH (found during the final run, E2, 12 December 2026).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

import pandas as pd

COUNTS = {"preprocessing": ("Telemetry_PreProcessingLeak.csv", "testInvo"),
          "overlap": ("FinalOverlapLeak.csv", "invo"),
          "multi_test": ("FinalNoTestDataWithMultiUse.csv", None)}
# column names of the fact files, as in render.py; only the counted column matters
COLUMNS = {"Telemetry_PreProcessingLeak.csv": ["trainModel", "train", "trainInvo", "trainMeth", "ctx1", "testModel",
                                               "test", "testInvo", "testMeth", "ctx2", "des", "src"],
           "FinalOverlapLeak.csv": ["trainModel", "train", "invo", "trainMeth", "ctx", "cnt"],
           "FinalNoTestDataWithMultiUse.csv": ["msg", "cnt"]}
TIMEOUT = 600


def read_counts(fact_dir: Path) -> dict:
    """Number of leakage instances of each type in a fact folder (0 when the file is missing or empty)."""
    out = {}
    for category, (name, column) in COUNTS.items():
        path = Path(fact_dir) / name
        if not path.exists() or path.stat().st_size == 0:
            out[category] = 0
            continue
        table = pd.read_csv(path, sep="\t", names=COLUMNS[name], dtype=str)
        out[category] = int(table[column].nunique()) if column else len(table)
    return out


def categories(counts: dict) -> set[str]:
    return {category for category, n in counts.items() if n > 0}


class StaticTool:
    """One of the two code tools; `name` is "yang" or "leakagedetector"."""

    def __init__(self, name: str):
        self.name = name

    def command(self, script: Path) -> tuple[list[str], dict, Path] | None:
        env = dict(os.environ)
        souffle = os.environ.get("LEAKBENCH_SOUFFLE")
        if souffle:
            env["PATH"] = souffle + os.pathsep + env.get("PATH", "")
        analysis_python = os.environ.get("LEAKBENCH_YANG_PYTHON")
        if analysis_python:      # the Python whose libraries Pyright reads the script's imports from (see above)
            env["PATH"] = str(Path(analysis_python).parent) + os.pathsep + env["PATH"]
        if self.name == "yang":
            repo, python = os.environ.get("LEAKBENCH_YANG_DIR"), os.environ.get("LEAKBENCH_YANG_PYTHON")
            if not repo or not python:
                return None
            return [python, "-m", "src.main", str(script), "-o"], env, Path(repo)
        program = os.environ.get("LEAKBENCH_LEAKAGEDETECTOR")
        if not program:
            return None
        return [program, str(script), "-o"], env, Path(program).parent

    def available(self) -> tuple[bool, str]:
        if self.command(Path("x.py")) is None:
            names = {"yang": "LEAKBENCH_YANG_DIR and LEAKBENCH_YANG_PYTHON", "leakagedetector": "LEAKBENCH_LEAKAGEDETECTOR"}
            return False, f"not installed (set {names[self.name]})"
        if self.name == "yang" and shutil.which("souffle", path=self.command(Path("x.py"))[1]["PATH"]) is None:
            return False, "souffle not found (set LEAKBENCH_SOUFFLE)"
        return True, ""

    def run(self, script: Path) -> dict:
        """Analyse one script (in its own folder) and return the counts and the reported categories."""
        command, env, cwd = self.command(script)
        start = time.time()
        result = subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True, timeout=TIMEOUT)
        fact_dir = script.parent / f"{script.stem}-fact"
        if result.returncode != 0 or not fact_dir.exists():
            return {"status": "error", "error": (result.stderr or result.stdout)[-300:], "seconds": time.time() - start}
        counts = read_counts(fact_dir)
        return {"status": "ok", "counts": counts, "reported": sorted(categories(counts)),
                "seconds": round(time.time() - start, 2)}


def version(name: str) -> str:
    if name == "yang":
        repo = os.environ.get("LEAKBENCH_YANG_DIR")
        if repo:
            try:
                return "commit " + subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=repo, capture_output=True,
                                                  text=True, check=True).stdout.strip()
            except (OSError, subprocess.CalledProcessError):
                return "unknown commit"
        return "not installed"
    program = os.environ.get("LEAKBENCH_LEAKAGEDETECTOR")
    return f"program {Path(program).name}" if program else "not installed"
