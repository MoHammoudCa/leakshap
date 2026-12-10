import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from leakdeflator import Audit, InputError


def _write_case(tmp_path, seed=7):
    """Patients with several rows, a random split, and 15 training rows copied into test."""
    rng = np.random.default_rng(seed)
    pid = np.repeat(np.arange(60), 5)
    signal = np.repeat(rng.normal(size=60), 5)
    data = pd.DataFrame({
        "pid": pid,
        "x": signal + 0.3 * rng.normal(size=300),
        "x2": rng.normal(size=300),
        "y": (signal + rng.normal(size=300) > 0).astype(int),
    })
    order = rng.permutation(300)
    split = np.array(["train"] * 300, dtype=object)
    split[order[230:]] = "test"
    copies = data.iloc[order[:15]]
    data = pd.concat([data, copies], ignore_index=True)
    split = np.concatenate([split, ["test"] * 15])
    data.insert(0, "uid", [f"r{i}" for i in range(len(data))])
    data.to_csv(tmp_path / "data.csv", index=False)
    pd.DataFrame({"row_id": data["uid"], "split": split}).to_csv(tmp_path / "split.csv", index=False)

    score = rng.uniform(size=len(data))
    dup = np.arange(300, 315)
    score[dup] = data["y"].to_numpy()[dup]
    pd.DataFrame({"row_id": data["uid"], "prediction": (score > 0.5).astype(int), "score": score}).to_csv(
        tmp_path / "preds.csv", index=False)
    return tmp_path


def test_retrain_audit_end_to_end(tmp_path):
    case = _write_case(tmp_path)
    audit = Audit.from_files(case / "data.csv", split=case / "split.csv", target="y", group_col="pid", id_col="uid")
    assert audit.mode == "retrain" and audit.task == "binary"
    findings = {f.leak_type: f for f in audit.detect()}
    assert findings["exact_duplicates"].n_affected == 15
    assert findings["group_leakage"].detected
    audit.confirm_proxies([])
    result = audit.quantify(n_boot=100)
    assert set(result.shapley) == {"group_leakage", "exact_duplicates"}
    assert sum(result.shapley.values()) == pytest.approx(result.inflation, abs=1e-9)
    assert result.inflation_ci[0] <= result.inflation <= result.inflation_ci[1]
    assert "inflation" in result.summary()
    json.dumps(result.to_dict())


def test_predictions_mode_end_to_end(tmp_path):
    case = _write_case(tmp_path)
    pd.read_csv(case / "data.csv").drop(columns=["pid"]).to_csv(case / "no_pid.csv", index=False)
    audit = Audit.from_files(case / "no_pid.csv", split=case / "split.csv", target="y", id_col="uid",
                             predictions=case / "preds.csv")
    assert audit.mode == "predictions"
    names = [f.leak_type for f in audit.detect()]
    assert "target_proxy" in names                      # flagged for the side check, never a player here
    result = audit.quantify(n_boot=100)
    assert "target_proxy" not in result.game.players
    assert result.reproduced == pytest.approx(result.leaky)
    assert result.shapley["exact_duplicates"] > 0
    assert result.baseline is not None and result.baseline.significant
    with pytest.raises(InputError, match="retrain mode"):
        audit.preprocessing_sensitivity()


def test_export_and_reproduce(tmp_path):
    case = _write_case(tmp_path)
    audit = Audit.from_files(case / "data.csv", split=case / "split.csv", target="y", group_col="pid", id_col="uid")
    audit.detect()
    audit.confirm_proxies([])
    result = audit.quantify(n_boot=50)
    audit.preprocessing_sensitivity(n_boot=50)
    out = case / "out"
    paths = audit.export(out)
    assert {p.name for p in paths} == {"report.html", "report.json", "environment.txt", "reproduce.py", "fixed_split.csv",
                                       "safe_pipeline.py", "model_info_sheet.md",
                                       "cleaned_data.csv", "removed_rows.csv"}
    safe = subprocess.run([sys.executable, str(out / "safe_pipeline.py")], capture_output=True, text=True, timeout=300)
    assert safe.returncode == 0, safe.stderr
    assert "on the corrected test set" in safe.stdout
    sheet = (out / "model_info_sheet.md").read_text()
    assert "L3.2" in sheet and "Leak found" in sheet

    report = json.loads((out / "report.json").read_text())
    assert report["results"]["inflation"]["value"] == pytest.approx(result.inflation)
    assert "preprocessing_sensitivity" in report

    fixed = pd.read_csv(out / "fixed_split.csv")
    assert set(fixed["split"]) <= {"train", "test", "removed"}
    data = pd.read_csv(case / "data.csv").set_index("uid")
    tr = set(data.loc[fixed.loc[fixed["split"] == "train", "row_id"], "pid"])
    te = set(data.loc[fixed.loc[fixed["split"] == "test", "row_id"], "pid"])
    assert tr.isdisjoint(te)

    run = subprocess.run([sys.executable, str(out / "reproduce.py")], capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stderr
    again = json.loads((out / "reproduced" / "report.json").read_text())
    assert again["results"]["inflation"]["value"] == pytest.approx(result.inflation, abs=1e-3)
    assert again["results"]["shapley"].keys() == report["results"]["shapley"].keys()


def test_quantify_requires_score_for_auc(tmp_path):
    case = _write_case(tmp_path)
    preds = pd.read_csv(case / "preds.csv").drop(columns=["score"])
    audit = Audit.from_files(case / "data.csv", split=case / "split.csv", target="y", id_col="uid", predictions=preds)
    with pytest.raises(InputError, match="needs a 'score' column"):
        audit.quantify(n_boot=0)
    result = audit.quantify(metric="accuracy", n_boot=0)
    assert result.bootstrap is None and result.inflation_ci is None


def test_confirm_proxies_validation(tmp_path):
    case = _write_case(tmp_path)
    audit = Audit.from_files(case / "data.csv", split=case / "split.csv", target="y", id_col="uid")
    audit.detect()
    with pytest.raises(InputError, match="Not feature columns"):
        audit.confirm_proxies(["y"])
    with pytest.raises(InputError, match="Run quantify"):
        audit.export(case / "out")
