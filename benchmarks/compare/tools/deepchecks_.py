"""Adapter for Deepchecks (tabular). Deepchecks runs in its own Python environment, set by
LEAKBENCH_DEEPCHECKS_PYTHON, because it needs older libraries than LeakDeflator (NumPy < 2, pandas < 2.3,
scikit-learn < 1.6; see setup/deepchecks.sh).

What each check is about, from Deepchecks' documentation (docs.deepchecks.com, version 0.19, tabular checks):
- TrainTestSamplesMix: test samples that also appear in the training data -> overlap
- IndexTrainTestLeakage: index values in both training and test data -> overlap
- DateTrainTestLeakageOverlap: test dates earlier than the latest training date -> time
- DateTrainTestLeakageDuplicates: test dates that also appear in the training data -> time
- FeatureLabelCorrelation: a single feature that predicts the label (PPS) -> proxy
- IdentifierLabelCorrelation: an index or date column that predicts the label -> proxy
- FeatureLabelCorrelationChange: a change in a feature's predictive power between train and test, which the
  documentation names a possible sign of leakage without saying which kind -> other
A check fires when one of its default conditions fails. A check that cannot run (for example a date check on
data without dates) does not fire.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

CATEGORY = {"TrainTestSamplesMix": "overlap", "IndexTrainTestLeakage": "overlap",
            "DateTrainTestLeakageOverlap": "time", "DateTrainTestLeakageDuplicates": "time",
            "FeatureLabelCorrelation": "proxy", "IdentifierLabelCorrelation": "proxy",
            "FeatureLabelCorrelationChange": "other"}
RUNNER = Path(__file__).with_name("deepchecks_runner.py")
TIMEOUT = 600


def fired(report: dict) -> list[str]:
    """Names of the checks with a failed condition."""
    return sorted({r["check"] for r in report["results"]
                   if any(not c["passed"] for c in r.get("conditions", []))})


def categories(report: dict) -> set[str]:
    return {CATEGORY[name] for name in fired(report)}


PPS_THRESHOLD = 0.8     # FeatureLabelCorrelation's default condition: every feature's PPS below 0.8


def proxy_columns(report: dict) -> list[str] | None:
    """The features FeatureLabelCorrelation flags (PPS at or above its condition's threshold, on the training or
    the test data); None when the report does not hold the per-feature values (runs before E2)."""
    entries = [r for r in report["results"] if r["check"] == "FeatureLabelCorrelation" and "error" not in r]
    if not entries or any("value" not in r for r in entries):
        return None
    flagged = set()
    for entry in entries:
        if any(not c["passed"] for c in entry.get("conditions", [])):
            flagged |= {name for name, pps in entry["value"].items() if pps >= PPS_THRESHOLD}
    return sorted(flagged)


def available() -> tuple[bool, str]:
    python = os.environ.get("LEAKBENCH_DEEPCHECKS_PYTHON")
    if not python or not Path(python).exists():
        return False, "not installed (set LEAKBENCH_DEEPCHECKS_PYTHON)"
    return True, ""


def run(case: Path) -> dict:
    """Run the checks on a case folder (data.csv and meta.json) and return what fired."""
    python = os.environ["LEAKBENCH_DEEPCHECKS_PYTHON"]
    result = subprocess.run([python, str(RUNNER), str(case)], capture_output=True, text=True, timeout=TIMEOUT)
    path = case / "deepchecks.json"
    if result.returncode != 0 or not path.exists():
        return {"status": "error", "error": (result.stderr or result.stdout)[-300:]}
    report = json.loads(path.read_text())
    return {"status": "ok", "fired": fired(report), "reported": sorted(categories(report)),
            "proxy_columns": proxy_columns(report), "seconds": report["seconds"], "version": report["version"]}


def version() -> str:
    ok, _ = available()
    if not ok:
        return "not installed"
    python = os.environ["LEAKBENCH_DEEPCHECKS_PYTHON"]
    out = subprocess.run([python, "-c", "import warnings; warnings.filterwarnings('ignore'); import deepchecks; "
                          "print(deepchecks.__version__)"], capture_output=True, text=True)
    return out.stdout.strip() or "unknown"
