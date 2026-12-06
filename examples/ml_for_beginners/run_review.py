"""The reviewer's side: check the lesson's reported accuracy with LeakDeflator's reviewer mode.

Run from this folder:  python run_review.py      (about a minute)

It first makes the files an author would share (make_files.py), then audits them as a reviewer would: the
shared data, split and predictions, and the reported accuracy of 0.80. The report is written to
output/review/. Finally, because the lesson also publishes the table from before SMOTE, it checks the
detection against the truth: rows 2448 and later of the published file are the synthetic ones.
"""
from pathlib import Path

import pandas as pd

import make_files
from leakdeflator import Audit

HERE = Path(__file__).parent
FIRST_SYNTHETIC = 2448    # the first 2448 rows equal the original cuisines.csv, row by row (README)


def truth_check(audit) -> dict:
    """Synthetic test rows found and real test rows removed by the fixes, and the accuracy of the shared
    predictions on the real test rows only: the true reviewer-filter score, which LeakDeflator estimates."""
    removed = audit.removed_rows()
    removed = removed[removed["split_before"] == "test"]
    split = pd.read_csv(make_files.SHARED / "split.csv")
    test_ids = split.loc[split["split"] == "test", "row_id"]
    synthetic = set(test_ids[test_ids >= FIRST_SYNTHETIC])
    taken = set(removed["row_id"].astype(int))
    predictions = pd.read_csv(make_files.SHARED / "predictions.csv").merge(
        pd.read_csv(make_files.SHARED / "data.csv", usecols=["row_id", "cuisine"]), on="row_id")
    correct = predictions["prediction"] == predictions["cuisine"]
    real = predictions["row_id"] < FIRST_SYNTHETIC
    return {"test_rows": len(test_ids), "synthetic_test_rows": len(synthetic),
            "synthetic_removed": len(taken & synthetic), "real_removed": len(taken - synthetic),
            "removed_by": removed["reason"].value_counts().to_dict(),
            "accuracy_all": float(correct.mean()), "accuracy_real": float(correct[real].mean()),
            "true_inflation": float(correct.mean() - correct[real].mean())}


def main(n_boot: int = 2000) -> dict:
    author = make_files.main()
    shared = make_files.SHARED
    audit = Audit.review(shared / "data.csv", split=shared / "split.csv", target="cuisine", reported="0.80",
                         reported_metric="accuracy", predictions=shared / "predictions.csv", id_col="row_id")
    for finding in audit.detect():
        print(finding.message)
    result = audit.quantify(n_boot=n_boot)
    print()
    print(result.summary())
    audit.export(HERE / "output" / "review")

    check = truth_check(audit)
    print()
    print(f"Truth check: {check['synthetic_removed']} of the {check['synthetic_test_rows']} synthetic test rows "
          f"were removed, and {check['real_removed']} of the "
          f"{check['test_rows'] - check['synthetic_test_rows']} real test rows; removed by {check['removed_by']}.")
    print(f"Accuracy of the shared predictions: {check['accuracy_all']:.3f} on all test rows, "
          f"{check['accuracy_real']:.3f} on the real ones only, so the true inflation is "
          f"{round(check['true_inflation'], 3) + 0.0:+.3f}.")
    return {"author": author, "result": result, "truth": check, "audit": audit}


if __name__ == "__main__":
    main()
