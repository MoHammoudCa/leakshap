"""A check of the Parkinson's audit with grouped cross-validation (Dr. Kadry's review, A4 and B14).

LeakDeflator corrects the random split with one new patient-wise split plus five more, so only about 9 of the
42 patients are tested each time and the corrected score's interval is wide. Here the corrected evaluation
(total_UPDRS dropped, no patient on both sides) is repeated by grouped 5-fold cross-validation over all 42
patients, so every patient is tested once, with LeakDeflator's own reference model. R² and RMSE (in UPDRS
points) are given with 95% intervals from a bootstrap over patients. The tool's defaults are unchanged.

Run from this folder:  python grouped_cv.py            (writes grouped_cv.md, about a minute)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from leakdeflator import Audit
from leakdeflator.core.evaluate import build_pipeline, prepare_features

HERE = Path(__file__).parent
TARGET, GROUP, PROXY = "motor_UPDRS", "subject#", "total_UPDRS"


def r2(y, p) -> float:
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - np.mean(y)) ** 2))


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((y - p) ** 2)))


def patient_bootstrap(y, p, groups, n_boot: int, seed: int) -> dict:
    """95% intervals of R² and RMSE from resampling whole patients."""
    rng = np.random.default_rng(seed)
    ids = np.unique(groups)
    rows = {g: np.flatnonzero(groups == g) for g in ids}
    r2s, rmses = [], []
    for _ in range(n_boot):
        take = np.concatenate([rows[g] for g in rng.choice(ids, size=len(ids), replace=True)])
        r2s.append(r2(y[take], p[take]))
        rmses.append(rmse(y[take], p[take]))
    q = lambda v: (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975)))  # noqa: E731
    return {"r2_ci": q(r2s), "rmse_ci": q(rmses)}


def grouped_cv(frame: pd.DataFrame, features: list[str], target: str, group: str, folds: int = 5,
               seed: int = 42, n_boot: int = 2000) -> dict:
    """Out-of-fold predictions for every row, no group on both sides of any fold."""
    y = frame[target].to_numpy(dtype=float)
    groups = frame[group].to_numpy()
    X = prepare_features(frame[features])
    pred = np.empty(len(frame))
    for train, test in GroupKFold(n_splits=folds).split(X, y, groups):
        model = build_pipeline(X.iloc[train], "regression", seed=seed)
        model.fit(X.iloc[train], y[train])
        pred[test] = model.predict(X.iloc[test])
    out = {"r2": r2(y, pred), "rmse": rmse(y, pred), "n_groups": len(np.unique(groups))}
    out.update(patient_bootstrap(y, pred, groups, n_boot, seed))
    return out


def tool_estimate(metric: str) -> dict:
    """LeakDeflator's own audit of the example, with the metric given."""
    audit = Audit.from_files(HERE / "parkinsons_updrs.data", split=HERE / "random_split.csv", target=TARGET,
                             group_col=GROUP, seed=42)
    audit.detect()
    audit.confirm_proxies([PROXY])
    result = audit.quantify(metric=metric)
    boot = result.interval
    return {"leaky": result.leaky, "corrected": result.corrected,
            "leaky_ci": boot.leaky_ci if boot else None, "corrected_ci": boot.corrected_ci if boot else None}


def fmt(value, ci) -> str:
    return f"{value:.3f} ({ci[0]:.3f} to {ci[1]:.3f})" if ci else f"{value:.3f}"


def main() -> None:
    frame = pd.read_csv(HERE / "parkinsons_updrs.data")
    features = [c for c in frame.columns if c not in (TARGET, GROUP, PROXY)]
    cv = grouped_cv(frame, features, TARGET, GROUP)
    tool_r2, tool_rmse = tool_estimate("r2"), tool_estimate("rmse")
    lines = [
        "# Parkinson's example: the corrected score by grouped cross-validation", "",
        "Dr. Kadry's review (A4, B14). R² and RMSE in UPDRS points, 95% intervals. Written by `grouped_cv.py`.", "",
        "| Evaluation | R² | RMSE (UPDRS points) |",
        "| --- | --- | --- |",
        f"| As reported: random split, all features | {fmt(tool_r2['leaky'], tool_r2['leaky_ci'])} | "
        f"{fmt(tool_rmse['leaky'], tool_rmse['leaky_ci'])} |",
        f"| LeakDeflator's corrected estimate (one patient-wise split plus five more) | "
        f"{fmt(tool_r2['corrected'], tool_r2['corrected_ci'])} | {fmt(tool_rmse['corrected'], tool_rmse['corrected_ci'])} |",
        f"| Grouped 5-fold cross-validation over all {cv['n_groups']} patients, {PROXY} dropped | "
        f"{fmt(cv['r2'], cv['r2_ci'])} | {fmt(cv['rmse'], cv['rmse_ci'])} |", "",
        "Intervals: LeakDeflator's own (pooled over its splits); for cross-validation, a bootstrap of the 42 "
        "patients (2,000 samples) on the out-of-fold predictions.",
    ]
    (HERE / "grouped_cv.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
