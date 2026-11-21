"""The result object every detector returns."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Finding:
    """What one detector found in one audit.

    Attributes:
        leak_type: Short identifier of the leakage type, e.g. ``"exact_duplicates"``.
        detected: True when at least one leaking test row (or feature) was found.
        n_affected: Number of test rows (or features) affected by the leak.
        share: ``n_affected`` as a fraction of the test set (0 for feature-level leaks).
        message: One plain-language sentence for the GUI and the report.
        details: Extra, detector-specific information (indices, thresholds, groups).
    """

    leak_type: str
    detected: bool
    n_affected: int
    share: float
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dictionary (numpy arrays become lists)."""
        clean: dict[str, Any] = {}
        for key, value in self.details.items():
            if hasattr(value, "tolist"):
                value = value.tolist()
            clean[key] = value
        return {
            "leak_type": self.leak_type,
            "detected": self.detected,
            "n_affected": int(self.n_affected),
            "share": float(self.share),
            "message": self.message,
            "details": clean,
        }
