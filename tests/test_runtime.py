"""The run-time measurement (WP10b, W5), in a small form."""
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCH))

import runtime  # noqa: E402


def test_more_leaks_mean_more_players_and_fits_only_for_model_fixes():
    table = runtime.measure(sizes=[1, 3], times=1, n_boot=0, n_repeats=0)
    one, three = table.iloc[0], table.iloc[1]
    assert three["players"] > one["players"]
    assert three["combinations"] == 2 ** three["players"]
    # dup and near are row filters: only the group re-split needs fits beyond the plain model
    assert three["model_fits_per_split"] == 2 ** three["refit_players"]
