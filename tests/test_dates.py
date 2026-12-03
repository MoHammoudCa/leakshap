"""Reading the time column: ISO 8601 first, then day/month or month/day from the data."""
import json
import warnings

import numpy as np
import pandas as pd
import pytest

from leakdeflator import Audit, InputError, TemporalLeakageDetector
from leakdeflator.cli import main
from leakdeflator.core.detectors import parse_time
from leakdeflator.core.state import AuditState


def seconds(*stamps):
    """Expected seconds since 1970 UTC, each date read on its own."""
    return np.array([pd.to_datetime(stamp, utc=True).value / 1e9 for stamp in stamps])


def test_iso_dates_are_read_exactly_with_or_without_time_zones():
    values, note = parse_time(pd.Series(["2021-03-04", "2021-03-05 08:30"], name="t"))
    assert note is None
    np.testing.assert_allclose(values, seconds("2021-03-04", "2021-03-05 08:30"))
    values, note = parse_time(pd.Series(["2021-03-04T10:00:00+02:00", "2021-03-04T09:00:00Z"], name="t"))
    assert note is None
    np.testing.assert_allclose(values, seconds("2021-03-04T08:00:00Z", "2021-03-04T09:00:00Z"))


def test_dates_with_and_without_a_time_zone_read_the_same_on_every_pandas_version():
    # pandas 2.3 applies the +02:00 of one row to the row without a zone; pandas 2.0 and 3 do not
    series = pd.Series(["2021-03-04", "2021-03-04T10:00:00+02:00", "2021-03-05 08:30"], name="t")
    values, note = parse_time(series)
    np.testing.assert_allclose(values, seconds("2021-03-04", "2021-03-04T08:00:00Z", "2021-03-05 08:30"))
    assert "time zone" in note and "UTC" in note


def test_day_first_is_decided_on_the_whole_column_when_zones_are_mixed():
    values, note = parse_time(pd.Series(["25/03/2021 10:00 +02:00", "03/04/2021 09:00"], name="t"))
    np.testing.assert_allclose(values, seconds("2021-03-25T08:00:00Z", "2021-04-03 09:00"))
    assert "time zone" in note and "month/day" not in note


def test_day_first_is_recognised_from_a_day_above_12():
    values, note = parse_time(pd.Series(["25/03/2021", "03/04/2021"], name="t"))
    assert note is None
    np.testing.assert_allclose(values, seconds("2021-03-25", "2021-04-03"))


def test_month_first_is_recognised_from_a_month_position_above_12():
    values, note = parse_time(pd.Series(["03/25/2021", "04/03/2021"], name="t"))
    assert note is None
    np.testing.assert_allclose(values, seconds("2021-03-25", "2021-04-03"))


def test_ambiguous_dates_are_read_month_first_with_a_note():
    values, note = parse_time(pd.Series(["03/04/2021", "05/06/2021"], name="t"))
    np.testing.assert_allclose(values, seconds("2021-03-04", "2021-05-06"))
    assert "'03/04/2021'" in note and "month/day" in note and "date format" in note


def test_a_given_date_format_is_used_and_removes_the_note():
    values, note = parse_time(pd.Series(["03/04/2021", "05/06/2021"], name="t"), date_format="%d/%m/%Y")
    assert note is None
    np.testing.assert_allclose(values, seconds("2021-04-03", "2021-06-05"))


def test_a_wrong_date_format_is_an_input_error():
    with pytest.raises(InputError, match="does not match the date format '%Y-%m-%d'"):
        parse_time(pd.Series(["03/04/2021", "05/06/2021"], name="t"), date_format="%Y-%m-%d")


def test_a_column_mixing_day_first_and_month_first_is_an_input_error():
    with pytest.raises(InputError, match="mixes day/month and month/day"):
        parse_time(pd.Series(["25/03/2021", "03/25/2021"], name="t"))


def test_unreadable_dates_are_an_input_error():
    with pytest.raises(InputError, match="could not be read"):
        parse_time(pd.Series(["not a date", "x"], name="t"))


def test_no_pandas_warning_when_reading_dates():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        parse_time(pd.Series(["2021-03-04", "4 March 2021", "03/04/2021"], name="t"))


def dated_state(days_first=True, n=200):
    """`n` rows on `n` days written day/month; a random split, so the test set has early rows."""
    days = pd.date_range("2021-01-01", periods=n, freq="2D")
    text = days.strftime("%d/%m/%Y" if days_first else "%m/%d/%Y")
    rng = np.random.default_rng(0)
    data = pd.DataFrame({"when": text, "x": rng.normal(size=n), "y": rng.normal(size=n)})
    order = rng.permutation(n)
    cut = int(0.8 * n)
    return AuditState(data, "y", np.sort(order[:cut]), np.sort(order[cut:]), time_col="when"), days


def test_the_temporal_detector_uses_the_date_format_in_its_fix():
    state, days = dated_state()
    detector = TemporalLeakageDetector(date_format="%d/%m/%Y")
    finding = detector.detect(state)
    assert finding.detected and "date_note" not in finding.details
    fixed = detector.fix(state)
    assert days[fixed.train_idx].max() < days[fixed.test_idx].min()


def test_an_ambiguous_time_column_puts_the_note_in_the_finding():
    data = pd.DataFrame({"when": ["03/04/2021", "05/06/2021", "07/08/2021", "09/10/2021"],
                         "y": [1.0, 2.0, 3.0, 4.0]})
    state = AuditState(data, "y", np.array([1, 3]), np.array([0, 2]), time_col="when")
    finding = TemporalLeakageDetector().detect(state)
    assert "month/day" in finding.details["date_note"] and "month/day" in finding.message


def test_audit_and_cli_pass_the_date_format_on(tmp_path):
    state, _ = dated_state()
    audit = Audit(state)
    audit.detect(date_format="%d/%m/%Y")
    assert audit.settings["date_format"] == "%d/%m/%Y"
    assert audit.detectors["temporal_leakage"].date_format == "%d/%m/%Y"

    split = np.where(np.isin(np.arange(len(state.data)), state.train_idx), "train", "test")
    state.data.assign(split=split).to_csv(tmp_path / "data.csv", index=False)
    code = main([str(tmp_path / "data.csv"), "--split", "split", "--target", "y", "--time", "when",
                 "--date-format", "%d/%m/%Y", "--n-boot", "50", "--repeats", "0", "--out", str(tmp_path / "out")])
    assert code in (0, 1)
    report = json.loads((tmp_path / "out" / "report.json").read_text())
    assert report["settings"]["date_format"] == "%d/%m/%Y"
    assert "date_format='%d/%m/%Y'" in (tmp_path / "out" / "reproduce.py").read_text()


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
    from leakdeflator.core.evaluate import prepare_features

    frame = pd.DataFrame({"when": pd.to_datetime(["1970-01-02", "2021-03-04"])})
    np.testing.assert_allclose(prepare_features(frame)["when"], [86400.0, seconds("2021-03-04")[0]])
