"""Adapter for bioLeak (R). Runs bioleak_audit.R with the Rscript named by LEAKBENCH_RSCRIPT.

What counts as a finding, from bioLeak's documentation (vignette "bioLeak-intro", section "Audit leakage with
audit_leakage()"):
- duplicate and near-duplicate detection across train/test folds -> overlap (any cross-fold pair)
- target leakage scan: features flagged as proxies -> proxy
- the permutation gap tests "whether model signal is non-random"; the guide says it does not tell real from
  leaked signal, so it is recorded but not counted as a finding.
bioLeak audits with its own 5-fold cross-validation on all rows of the case, as its guide shows.

delta_lsi() (Delta LSI) estimates leakage-induced inflation between a naive pipeline and a guarded pipeline that
the user builds. The comparison runs it where the user could build the guarded pipeline (a known group or
time column) and reports the estimate and whether bioLeak gives a valid interval.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).with_name("bioleak_audit.R")
TIMEOUT = 3600


def categories(report: dict) -> set[str]:
    found = set()
    if (report.get("duplicate_pairs") or 0) > 0:
        found.add("overlap")
    if report.get("proxy_features"):
        found.add("proxy")
    return found


def available() -> tuple[bool, str]:
    rscript = os.environ.get("LEAKBENCH_RSCRIPT")
    if not rscript or not Path(rscript).exists():
        return False, "not installed (set LEAKBENCH_RSCRIPT)"
    return True, ""


def run(case: Path, mode: str = "audit", permutations: str = "fixed") -> dict:
    """mode "audit" (findings) or "delta" (Delta LSI); permutations "fixed" (fast) or "refit" (bioLeak's default)."""
    rscript = os.environ["LEAKBENCH_RSCRIPT"]
    result = subprocess.run([rscript, str(SCRIPT), str(case), mode, permutations], capture_output=True, text=True,
                            timeout=TIMEOUT)
    path = case / f"bioleak_{mode}.json"
    if result.returncode != 0 or not path.exists():
        return {"status": "error", "error": (result.stderr or result.stdout)[-300:]}
    report = json.loads(path.read_text())
    if report.get("error"):
        return {"status": "not possible", "error": report["error"], **report}
    if mode == "audit":
        return {"status": "ok", "reported": sorted(categories(report)),
                "proxy_columns": sorted(report.get("proxy_features") or []), **report}
    return {"status": "ok", **report}


def version() -> str:
    ok, _ = available()
    if not ok:
        return "not installed"
    out = subprocess.run([os.environ["LEAKBENCH_RSCRIPT"], "-e", "cat(as.character(packageVersion('bioLeak')))"],
                         capture_output=True, text=True)
    return out.stdout.strip() or "unknown"
