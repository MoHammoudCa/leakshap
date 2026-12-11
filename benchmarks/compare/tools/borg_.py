"""Adapter for BORG (R, CRAN 0.3.1; the GitHub tag v0.3.1, commit 704be8a). Runs borg_audit.R with the Rscript
named by LEAKBENCH_RSCRIPT.

BORG runs in validation mode on the case's own split, with the group and time columns when the case's user knows
them (see borg_audit.R). What counts as a finding, from BORG's documentation and its source at the tag (fixed
before the comparison run):
- a hard violation that stops BORG: "train_idx and test_idx overlap" -> overlap; "Groups appear in both train and
  test" -> group; "Temporal ordering violated" -> time;
- a risk it returns, at any severity: index_overlap, duplicate_rows -> overlap; temporal, temporal_leak -> time;
  target_leakage_* (direct, proxy, group mean, categorical, naming) -> proxy; preprocessing_leak,
  feature_engineering_* and rolling_feature_leak -> preprocessing; any other type -> other.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).with_name("borg_audit.R")
TIMEOUT = 600
VIOLATIONS = {"train_idx and test_idx overlap": "overlap", "Groups appear in both train and test": "group",
              "Temporal ordering violated": "time"}
RISKS = {"index_overlap": "overlap", "duplicate_rows": "overlap", "temporal": "time", "temporal_leak": "time",
         "preprocessing_leak": "preprocessing", "rolling_feature_leak": "preprocessing"}


def category(risk_type: str) -> str:
    if risk_type in RISKS:
        return RISKS[risk_type]
    if risk_type.startswith("target_leakage"):
        return "proxy"
    if risk_type.startswith("feature_engineering"):
        return "preprocessing"
    return "other"


def proxy_columns(report: dict) -> list[str]:
    """The columns of BORG's target-leakage risks (its source_object names them: "data.frame$<column>")."""
    names = set()
    for risk in report.get("risks") or []:
        source = risk.get("source_object") or ""
        if risk["type"].startswith("target_leakage") and "$" in str(source):
            names.add(str(source).split("$", 1)[1])
    return sorted(names)


def categories(report: dict) -> set[str]:
    found = {category(risk["type"]) for risk in report.get("risks") or []}
    violation = report.get("hard_violation") or ""
    found |= {name for text, name in VIOLATIONS.items() if text in violation}
    if violation and not any(text in violation for text in VIOLATIONS):
        found.add("other")
    return found


def available() -> tuple[bool, str]:
    rscript = os.environ.get("LEAKBENCH_RSCRIPT")
    if not rscript or not Path(rscript).exists():
        return False, "not installed (set LEAKBENCH_RSCRIPT)"
    return True, ""


def run(case: Path) -> dict:
    try:
        result = subprocess.run([os.environ["LEAKBENCH_RSCRIPT"], str(SCRIPT), str(case)], capture_output=True,
                                text=True, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        return {"status": "timeout"}
    path = case / "borg.json"
    if result.returncode != 0 or not path.exists():
        return {"status": "error", "error": (result.stderr or result.stdout)[-300:]}
    report = json.loads(path.read_text())
    if report.get("error"):
        return {"status": "error", **report}
    return {"status": "ok", "reported": sorted(categories(report)), "proxy_columns": proxy_columns(report), **report}


def version() -> str:
    ok, _ = available()
    if not ok:
        return "not installed"
    out = subprocess.run([os.environ["LEAKBENCH_RSCRIPT"], "-e", "cat(as.character(packageVersion('BORG')))"],
                         capture_output=True, text=True)
    return out.stdout.strip() or "not installed"
