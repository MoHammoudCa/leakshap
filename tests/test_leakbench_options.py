"""LeakBench audits with another model (WP10b, W3) or other thresholds (WP10b, W2: re-auditing under the
values a leave-one-dataset-out fold chose)."""
import sys
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCH))

import leakbench  # noqa: E402
from leakbench import engine, oracle, run  # noqa: E402

from leakdeflator.core import audit as audit_module  # noqa: E402


def quiet(*_):
    pass


def test_the_linear_model_is_used_for_the_audit_and_the_truth():
    row = leakbench.run_one("synthetic", {"dup": "high"}, seed=0, n_boot=0, model="linear")
    assert row["model"] == "linear"
    clean = oracle.twin_score("synthetic", 0, model="linear")
    assert row["true_inflation"] == pytest.approx(row["leaky"] - clean)
    assert clean != oracle.twin_score("synthetic", 0)                    # another model, another score


def test_a_tiny_near_copy_bar_finds_no_planted_copy():
    assert leakbench.run_one("synthetic", {"near": "high"}, seed=0, n_boot=0)["detected_near"]
    assert not leakbench.run_one("synthetic", {"near": "high"}, seed=0, n_boot=0, near_ratio=1e-9)["detected_near"]


def test_the_proxy_rule_can_be_set_for_one_audit_and_is_restored():
    with run.proxy_rule(0.7):
        assert audit_module.TargetProxyDetector().alone_min == 0.7
    assert audit_module.TargetProxyDetector().alone_min == run.DEFAULT_ALONE_MIN
    with run.proxy_rule(None):
        assert audit_module.TargetProxyDetector().alone_min is None


def test_a_configuration_can_choose_the_model(tmp_path):
    assert leakbench.CONFIGS["detection_linear"]["model"] == "linear"
    assert {k: v for k, v in leakbench.CONFIGS["detection_linear"].items() if k != "model"}.items() <= \
        leakbench.CONFIGS["detection"].items()
    engine.run_config("linear_quick", out=tmp_path, max_tasks=1, echo=quiet)
    line = (tmp_path / engine.PARTIAL).read_text(encoding="utf-8").splitlines()[0]
    assert '"model": "linear"' in line
