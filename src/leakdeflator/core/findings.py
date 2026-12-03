from dataclasses import dataclass, field


@dataclass(frozen=True)
class Finding:
    """What one detector found in one audit."""

    leak_type: str
    detected: bool
    n_affected: int
    share: float
    message: str
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Return a JSON-friendly dictionary."""
        details = {}
        for key, value in self.details.items():
            details[key] = value.tolist() if hasattr(value, "tolist") else value
        return {
            "leak_type": self.leak_type,
            "detected": self.detected,
            "n_affected": int(self.n_affected),
            "share": float(self.share),
            "message": self.message,
            "details": details,
        }
