"""leakshap: quantify and attribute data-leakage inflation in ML evaluations."""

from leakshap.core.detectors import (
    Detector,
    ExactDuplicateDetector,
    GroupLeakageDetector,
    NearDuplicateDetector,
    suggest_group_columns,
)
from leakshap.core.findings import Finding
from leakshap.core.state import AuditState

__version__ = "0.1.0.dev0"

__all__ = [
    "AuditState",
    "Detector",
    "ExactDuplicateDetector",
    "Finding",
    "GroupLeakageDetector",
    "NearDuplicateDetector",
    "suggest_group_columns",
    "__version__",
]
