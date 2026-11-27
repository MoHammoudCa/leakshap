import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).parent.parent / "benchmarks" / "leakbench.py"


def load_leakbench():
    spec = importlib.util.spec_from_file_location("leakbench", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_planted_duplicates_are_found_and_measured():
    leakbench = load_leakbench()
    row = leakbench.run_one("synthetic", {"dup": "high"}, seed=0, n_boot=50)
    assert row["detected_dup"]
    assert row["inflation"] > 0
    assert row["efficiency_gap"] < 1e-9


def test_clean_data_has_no_planted_leak_flagged():
    leakbench = load_leakbench()
    row = leakbench.run_one("synthetic", {}, seed=0, n_boot=50)
    assert not any(row[f"detected_{short}"] for short in leakbench.LEAK_NAMES)
