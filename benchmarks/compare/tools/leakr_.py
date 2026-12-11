"""Adapter for leakr (R, CRAN 0.1.0; the GitHub tag v0.1.0). Runs leakr_audit.R with the Rscript named by
LEAKBENCH_RSCRIPT.

What runs, from leakr's README and the package as published (see leakr_audit.R): leakr_audit() with its defaults
runs no detector in 0.1.0, so its result is recorded but cannot find anything; the two detectors the package
contains are run as the README shows them.

What counts as a finding (fixed before the comparison run):
- the train/test detector reports at least one row of the test set whose hash equals a training row's -> overlap
  (any severity; the README calls it "train/test contamination");
- the temporal detector reports at least one test row not later than the last training time plus its lookahead
  window -> time (any severity). It runs only when the case's user knows the time column.

leakr 0.1.0's temporal detector raises its count by itself when the test set has exactly 5 or 50 rows (a rule left
for its own tests); the test-set size is recorded with every result, so such a case can be found.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).with_name("leakr_audit.R")
TIMEOUT = 600


def categories(report: dict) -> set[str]:
    found = set()
    if (report.get("train_test_overlaps") or 0) > 0:
        found.add("overlap")
    if (report.get("temporal_leaks") or 0) > 0:
        found.add("time")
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
    path = case / "leakr.json"
    if result.returncode != 0 or not path.exists():
        return {"status": "error", "error": (result.stderr or result.stdout)[-300:]}
    report = json.loads(path.read_text())
    return {"status": "ok", "reported": sorted(categories(report)), "proxy_columns": [], **report}


def version() -> str:
    ok, _ = available()
    if not ok:
        return "not installed"
    out = subprocess.run([os.environ["LEAKBENCH_RSCRIPT"], "-e", "cat(as.character(packageVersion('leakr')))"],
                         capture_output=True, text=True)
    return out.stdout.strip() or "not installed"
