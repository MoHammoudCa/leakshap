"""The re-audit case on ML-For-Beginners' cuisines lessons runs and gives the facts its README states (WP6, 6.5).

The rules of the case were fixed before it was run (WP6 plan v5, section 15). The test runs it in a copy of the
example folder, with fewer bootstrap samples than the README's run (about 25 seconds). It also records today's
limit: the oversampling detector cannot assess a table of 0/1 ingredient columns, so only the synthetic rows
that are exact copies are found. When the detector learns to read binary data, this test changes on purpose.
"""
import importlib
import shutil
import sys
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "ml_for_beginners"
pytest.importorskip("sklearn")


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    folder = tmp_path_factory.mktemp("ml_for_beginners")
    for name in ("make_files.py", "run_review.py"):
        shutil.copy(EXAMPLE / name, folder / name)
    shutil.copytree(EXAMPLE / "data", folder / "data")
    sys.path.insert(0, str(folder))
    try:
        for module in ("make_files", "run_review"):
            sys.modules.pop(module, None)
        run_review = importlib.import_module("run_review")
        yield run_review.main(n_boot=200), folder
    finally:
        sys.path.remove(str(folder))
        for module in ("make_files", "run_review"):
            sys.modules.pop(module, None)


def test_the_lesson_is_repeated_on_the_published_file(case):
    outcome, folder = case
    assert outcome["author"]["n_test"] == 1199                       # 30% of 3995 rows, as in the lesson
    assert outcome["author"]["accuracy"] == pytest.approx(0.819, abs=0.0005)
    assert {p.name for p in (folder / "output" / "shared").iterdir()} == {"data.csv", "split.csv",
                                                                         "predictions.csv"}


def test_the_reported_accuracy_is_consistent_and_not_inflated(case):
    outcome, _ = case
    result = outcome["result"]
    assert result.consistency.status == "consistent"
    truth = outcome["truth"]
    assert truth["accuracy_real"] == pytest.approx(truth["accuracy_all"], abs=0.002)   # true inflation ~ 0
    low, high = result.inflation_ci
    assert low <= truth["true_inflation"] <= high


def test_detection_against_the_truth_and_todays_limit(case):
    outcome, _ = case
    truth = outcome["truth"]
    assert truth["synthetic_test_rows"] == 480
    assert truth["removed_by"] == {"exact_duplicates": 303}
    assert truth["synthetic_removed"] == 256 and truth["real_removed"] == 47
    messages = " ".join(f.message for f in outcome["audit"].findings.values())
    assert "Cannot assess oversampling" in messages
