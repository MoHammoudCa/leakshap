"""Case study 1: Parkinson's telemonitoring with a naive random split.

Run from this folder:  python run_audit.py
"""
from pathlib import Path

from leakdeflator import Audit

here = Path(__file__).parent

audit = Audit.from_files(
    here / "parkinsons_updrs.data",
    split=here / "random_split.csv",
    target="motor_UPDRS",
    group_col="subject#",
    seed=42,
)
for finding in audit.detect():
    print(finding.message)
audit.confirm_proxies(["total_UPDRS"])
result = audit.quantify()
print()
print(result.summary())
audit.export(here / "output")
