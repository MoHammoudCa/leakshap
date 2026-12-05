"""A case is one folder the tools read: data.csv (rows with a __split__ column), meta.json and, for code-level
scenarios, the scripts. Data-level cases are LeakBench scenarios (the same planted data as the paper run);
code-level cases are the rows a generated script trains and scores on."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from leakbench.datasets import TARGET, TIME
from leakbench.plant import build

from . import codegen

SPLIT = "__split__"


def write_meta(case: Path, task: str, frame: pd.DataFrame, group_col: str | None, time_col: str | None) -> dict:
    text = [c for c in frame.columns if frame[c].dtype == object and c not in (TARGET, SPLIT, time_col)]
    # task as LeakBench names it ("binary", "multiclass" or "regression")
    meta = {"label": TARGET, "task": "binary" if task == "classification" else task,
            "group_col": group_col, "time_col": time_col, "text": text}
    (case / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def data_case(folder: Path, dataset: str, leaks: dict, seed: int) -> tuple[Path, dict]:
    """The LeakBench scenario as the user would hand it over: all rows, the split, and the group or time column
    when the user knows it (a hidden group has no column, so no tool is told about it)."""
    built = build(dataset, leaks, seed)
    case = folder
    case.mkdir(parents=True, exist_ok=True)
    frame = built.data.copy()
    frame[SPLIT] = np.asarray(built.split)
    frame.to_csv(case / "data.csv", index=False)
    meta = write_meta(case, built.task, frame, built.group_col, built.time_col)
    return case, meta


def code_case(root: Path, item: codegen.Script) -> tuple[Path, dict]:
    """Write the scripts and data into root/<script name>/, run the runnable script, and keep the rows it
    trained and scored on as the case's data.csv (the script's own input is kept as script_input.csv)."""
    case = codegen.write(item, root)
    result = subprocess.run([sys.executable, "-W", "ignore", "run_script.py"], cwd=case, capture_output=True,
                            text=True, timeout=600)
    if result.returncode != 0:
        raise RuntimeError(f"{item.name}: the generated script failed: {result.stderr[-300:]}")
    evaluated = pd.read_csv(case / "evaluated.csv")
    score = json.loads((case / "score.json").read_text())["score"]
    (case / "data.csv").rename(case / "script_input.csv")
    evaluated.to_csv(case / "data.csv", index=False)
    group = "entity" if "entity" in evaluated.columns else None
    time_col = TIME if TIME in evaluated.columns else None
    meta = write_meta(case, item.task, evaluated, group, time_col)
    meta["score"] = score
    return case, meta
