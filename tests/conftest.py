import numpy as np
import pandas as pd
import pytest

from leakdeflator import AuditState


@pytest.fixture
def clean_state() -> AuditState:
    """120 well-separated random rows, 90 train / 30 test, no leaks."""
    rng = np.random.default_rng(0)
    data = pd.DataFrame(
        {
            "x1": rng.normal(size=120),
            "x2": rng.normal(size=120),
            "x3": rng.integers(0, 1000, size=120),
            "y": rng.integers(0, 2, size=120),
        }
    )
    return AuditState(data=data, target="y", train_idx=np.arange(90), test_idx=np.arange(90, 120))


@pytest.fixture
def grouped_data() -> pd.DataFrame:
    """20 patients with 10 rows each."""
    rng = np.random.default_rng(1)
    patients = np.repeat([f"P{i:02d}" for i in range(20)], 10)
    return pd.DataFrame(
        {
            "patient_id": patients,
            "age": np.repeat(rng.integers(20, 80, size=20), 10),
            "signal": rng.normal(size=200),
            "y": rng.normal(size=200),
        }
    )
