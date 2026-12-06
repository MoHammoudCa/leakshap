"""Measuring a leak that only the code shows: the step the script fitted too early is run both ways on the
audited data, with the tool's reference model, and the difference in the score is reported."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from compare.script_cases import cases, example_data  # noqa: E402

from leakdeflator import Audit  # noqa: E402
from leakdeflator.core.evaluate import get_metric  # noqa: E402
from leakdeflator.core.sensitivity import effect_sentence, family_of, step_effect  # noqa: E402
from leakdeflator.core.state import AuditState  # noqa: E402
from leakdeflator.io.report import review_content, to_markdown  # noqa: E402
from leakdeflator.script import check_text  # noqa: E402

AUC = get_metric("roc_auc", "binary")


def noise(n=200, p=300, seed=0) -> pd.DataFrame:
    """Features that say nothing about the labels: any score above chance is leakage."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(size=(n, p)), columns=[f"f{i}" for i in range(p)]).assign(y=rng.integers(0, 2, n))


def noise_state() -> AuditState:
    return AuditState(noise(), "y", np.arange(150), np.arange(150, 200))


def text_of(rule: str, variant: str = "leaky", name: str | None = None) -> str:
    found = [c for c in cases(rule, variant) if name is None or c.name == name]
    return found[0].text


# --- the finding says which step it is about ---

@pytest.mark.parametrize("rule, name, step", [("S1", "scaler_fit_transform", "StandardScaler"),
                                              ("S2", None, "SelectKBest")])
def test_a_finding_names_its_step(rule, name, step):
    (found,) = [f for f in check_text(text_of(rule, name=name)) if f.rule == rule]
    assert found.step == step


def test_other_findings_have_no_step():
    assert all(f.step is None for f in check_text(text_of("S9")) if f.rule == "S9")


def test_steps_are_sorted_into_families():
    assert family_of("StandardScaler") == family_of("SimpleImputer") == "impute_scale"
    assert family_of("SelectKBest") == family_of("RFE") == "select"
    assert family_of("PCA") == "reduce"
    assert family_of("TfidfVectorizer") is None and family_of(None) is None


# --- the measurement ---

def test_selecting_features_on_all_rows_lifts_the_score_of_noise():
    effect = step_effect(noise_state(), "binary", AUC, rule="S2", step="SelectKBest", model="linear", n_boot=200)
    assert effect.measured and effect.family == "select"
    assert abs(effect.correct - 0.5) < 0.2
    assert effect.delta > 0.1 and effect.leaky > effect.correct
    assert effect.delta_ci[0] <= effect.delta <= effect.delta_ci[1] and effect.delta_ci[0] > 0
    assert effect.rows == "test rows"
    assert "SelectKBest" in effect.stand_in


def test_scaling_on_all_rows_moves_little():
    rng = np.random.default_rng(1)
    data = pd.DataFrame({"a": rng.normal(size=300), "b": rng.normal(size=300)})
    data["y"] = (data["a"] + rng.normal(size=300) > 0).astype(int)
    state = AuditState(data, "y", np.arange(220), np.arange(220, 300))
    effect = step_effect(state, "binary", AUC, rule="S1", step="MinMaxScaler", model="linear", n_boot=50)
    assert effect.measured and effect.family == "impute_scale"
    assert abs(effect.delta) < 0.03


def test_a_step_fitted_before_cross_validation_is_measured_on_the_folds():
    effect = step_effect(noise_state(), "binary", AUC, rule="S3", step="SelectKBest", model="linear", n_boot=200)
    assert effect.measured and effect.rows == "cross-validation folds of the training rows"
    assert effect.delta > 0.1 and effect.delta_ci[0] > 0


def test_a_tree_model_and_scaling_come_with_a_warning():
    """Trees do not react to scaling, so a zero from the default model must not read as "no leak"."""
    rng = np.random.default_rng(1)
    data = pd.DataFrame({"a": rng.normal(size=300), "b": rng.normal(size=300)})
    data["y"] = (data["a"] + rng.normal(size=300) > 0).astype(int)
    state = AuditState(data, "y", np.arange(220), np.arange(220, 300))
    trees = step_effect(state, "binary", AUC, rule="S1", step="StandardScaler", model="boosting", n_boot=20)
    linear = step_effect(state, "binary", AUC, rule="S1", step="StandardScaler", model="linear", n_boot=20)
    assert "trees" in trees.note and linear.note == ""
    assert "trees" in effect_sentence(trees.to_dict()) and "-0.000" not in effect_sentence(trees.to_dict())


def test_the_same_inputs_give_the_same_numbers():
    one = step_effect(noise_state(), "binary", AUC, rule="S2", step="SelectKBest", model="linear", n_boot=50)
    two = step_effect(noise_state(), "binary", AUC, rule="S2", step="SelectKBest", model="linear", n_boot=50)
    assert one == two


def test_without_resampling_there_is_no_interval():
    effect = step_effect(noise_state(), "binary", AUC, rule="S2", step="SelectKBest", model="linear", n_boot=0)
    assert effect.measured and effect.delta_ci is None


def test_a_step_with_no_stand_in_is_not_measured():
    effect = step_effect(noise_state(), "binary", AUC, rule="S1", step="TfidfVectorizer", model="linear")
    assert not effect.measured and "TfidfVectorizer" in effect.reason
    assert effect.to_dict()["measured"] is False


def test_a_reduction_is_measured_with_pca():
    effect = step_effect(noise_state(), "binary", AUC, rule="S1", step="TruncatedSVD", model="linear", n_boot=20)
    assert effect.measured and effect.family == "reduce"
    assert effect.stand_in == "PCA keeping 10 of 300 components"


def test_folds_need_enough_rows_of_every_class():
    data = noise(n=100, p=5)
    data["y"] = [1, 1, 1] + [0] * 97
    state = AuditState(data, "y", np.arange(80), np.arange(80, 100))
    effect = step_effect(state, "binary", AUC, rule="S3", step="StandardScaler", model="linear")
    assert not effect.measured and "fewer than 5" in effect.reason


def test_it_works_for_regression():
    rng = np.random.default_rng(2)
    data = pd.DataFrame(rng.normal(size=(160, 200)), columns=[f"f{i}" for i in range(200)])
    data["y"] = rng.normal(size=160)
    state = AuditState(data, "y", np.arange(120), np.arange(120, 160))
    effect = step_effect(state, "regression", get_metric("r2", "regression"), rule="S2", step="SelectKBest",
                         model="linear", n_boot=50)
    assert effect.measured and effect.delta > 0


# --- inside an audit ---

@pytest.fixture
def files(tmp_path):
    data = noise(n=240, p=200, seed=3)
    data["split"] = np.where(np.arange(len(data)) < 180, "train", "test")
    data.to_csv(tmp_path / "data.csv", index=False)
    (tmp_path / "select.py").write_text(text_of("S2"))
    (tmp_path / "score_on_train.py").write_text(text_of("S9"))
    return tmp_path


def run(files, script, **options):
    audit = Audit.from_files(files / "data.csv", split="split", target="y", script=files / script)
    audit.detect()
    return audit, audit.quantify(n_repeats=0, model="linear", **options)


def test_an_audit_measures_what_the_script_leaked(files):
    audit, result = run(files, "select.py", n_boot=100)
    (found,) = [f for f in result.script["findings"] if f["rule"] == "S2"]
    effect = found["effect"]
    assert effect["measured"] and effect["delta"] > 0.05
    assert {"leaky", "correct", "delta", "delta_ci", "metric", "stand_in", "rows"} <= set(effect)
    assert audit.script_effects and audit.script_effects[0].rule == "S2"
    assert result.inflation == 0                    # still reported next to the game, not a player of it
    summary = result.summary()
    assert "Feature selection before the split" in summary
    assert "Measured with the tool's own model" in summary and result.metric in summary


def test_the_reviewer_report_gives_the_effect(files):
    audit = Audit.review(files / "data.csv", split="split", target="y", reported=0.9, reported_metric="roc_auc",
                         script=files / "select.py")
    audit.detect()
    audit.quantify(n_boot=50, n_repeats=0, model="linear")
    report = to_markdown(review_content(audit))
    assert "Effect on the score" in report and "SelectKBest keeping" in report
    assert "not the exact error of the reported score" in report


def test_findings_that_cannot_be_measured_get_no_effect(files):
    _, result = run(files, "score_on_train.py", n_boot=0)
    assert result.script["findings"] and all("effect" not in f for f in result.script["findings"])


def test_measuring_can_be_switched_off(files):
    audit, result = run(files, "select.py", n_boot=0, measure_script=False)
    assert audit.script_effects == [] and all("effect" not in f for f in result.script["findings"])


def test_a_measurement_that_breaks_does_not_stop_the_audit(files, monkeypatch):
    def broken(*args, **options):
        raise ValueError("no luck")

    monkeypatch.setattr("leakdeflator.core.audit.step_effect", broken)
    _, result = run(files, "select.py", n_boot=0)
    (found,) = [f for f in result.script["findings"] if f["rule"] == "S2"]
    assert found["effect"]["measured"] is False and "no luck" in found["effect"]["reason"]


def test_with_a_predictions_file_it_says_why_it_was_not_measured(files):
    data = pd.read_csv(files / "data.csv")
    test = data.index[data["split"] == "test"]
    score = np.random.default_rng(0).uniform(size=len(test))
    scores = pd.DataFrame({"row_id": test, "prediction": (score > 0.5).astype(int), "score": score})
    scores.to_csv(files / "predictions.csv", index=False)
    audit = Audit.from_files(files / "data.csv", split="split", target="y", predictions=files / "predictions.csv",
                             script=files / "select.py")
    audit.detect()
    result = audit.quantify(n_boot=0, n_repeats=0)
    (found,) = [f for f in result.script["findings"] if f["rule"] == "S2"]
    assert found["effect"]["measured"] is False and "predictions" in found["effect"]["reason"]
    assert "Not measured" in result.summary()


def test_the_example_data_gives_a_small_honest_number(tmp_path):
    """On ordinary data a scaler fitted too early moves the score very little, and the tool says so."""
    data = example_data()
    data["split"] = np.where(np.random.default_rng(7).uniform(size=len(data)) < 0.75, "train", "test")
    data.to_csv(tmp_path / "data.csv", index=False)
    (tmp_path / "train.py").write_text(text_of("S1", name="scaler_fit_transform"))
    audit = Audit.from_files(tmp_path / "data.csv", split="split", target="y", script=tmp_path / "train.py")
    audit.detect()
    result = audit.quantify(n_boot=50, n_repeats=0)
    (found,) = [f for f in result.script["findings"] if f["rule"] == "S1"]
    assert found["effect"]["measured"] and abs(found["effect"]["delta"]) < 0.05
