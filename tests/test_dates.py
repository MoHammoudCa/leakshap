"""Dates as seconds, whatever pandas' date resolution."""
import numpy as np
import pandas as pd

from leakshap import TemporalLeakageDetector
from leakshap.core.state import AuditState


def seconds(*stamps):
    """Expected seconds since 1970 UTC, each date read on its own."""
    return np.array([pd.to_datetime(stamp, utc=True).value / 1e9 for stamp in stamps])


def test_gap_is_in_seconds_for_dates_on_every_pandas_version():
    # pandas 3 stores dates in microseconds and pandas 2 in nanoseconds; the gap must mean seconds on both
    days = pd.date_range("2021-01-01", periods=100, freq="D")
    rng = np.random.default_rng(1)
    data = pd.DataFrame({"when": days, "x": rng.normal(size=100), "y": rng.normal(size=100)})
    order = rng.permutation(100)
    state = AuditState(data, "y", np.sort(order[:80]), np.sort(order[80:]), time_col="when")
    fixed = TemporalLeakageDetector(gap=3 * 86400).fix(state)          # a 3-day gap
    distance = days[fixed.test_idx].min() - days[fixed.train_idx].max()
    assert pd.Timedelta(days=3) < distance <= pd.Timedelta(days=4)
    assert len(fixed.train_idx) == 77                                   # 80 rows before the cutoff, 3 dropped


def test_date_features_become_seconds_on_every_pandas_version():
    from leakshap.core.evaluate import prepare_features

    frame = pd.DataFrame({"when": pd.to_datetime(["1970-01-02", "2021-03-04"])})
    np.testing.assert_allclose(prepare_features(frame)["when"], [86400.0, seconds("2021-03-04")[0]])
