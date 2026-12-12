"""Runs Deepchecks' leakage-related checks on one case. Executed with Deepchecks' own Python (see deepchecks_.py).

Usage: python deepchecks_runner.py <case folder>
Reads data.csv (with a __split__ column) and meta.json; writes deepchecks.json.

The checks and their conditions are exactly those of Deepchecks' default suites (data_integrity and
train_test_validation, deepchecks/tabular/suites/default_suites.py), restricted to the checks about leakage.
Single-dataset checks run on the training and the test data, as the suites run them.
"""
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import pandas as pd  # noqa: E402
from deepchecks.tabular import Dataset  # noqa: E402
from deepchecks.tabular.checks import (DateTrainTestLeakageDuplicates, DateTrainTestLeakageOverlap,  # noqa: E402
                                       FeatureLabelCorrelation, FeatureLabelCorrelationChange,
                                       IdentifierLabelCorrelation, IndexTrainTestLeakage, TrainTestSamplesMix)


def checks():
    """(name, check with its default-suite condition, runs on both datasets together?)"""
    return [
        ("TrainTestSamplesMix", TrainTestSamplesMix().add_condition_duplicates_ratio_less_or_equal(), True),
        ("IndexTrainTestLeakage", IndexTrainTestLeakage().add_condition_ratio_less_or_equal(), True),
        ("DateTrainTestLeakageOverlap", DateTrainTestLeakageOverlap().add_condition_leakage_ratio_less_or_equal(), True),
        ("DateTrainTestLeakageDuplicates", DateTrainTestLeakageDuplicates().add_condition_leakage_ratio_less_or_equal(), True),
        ("FeatureLabelCorrelationChange", FeatureLabelCorrelationChange().add_condition_feature_pps_difference_less_than(), True),
        ("FeatureLabelCorrelation", FeatureLabelCorrelation().add_condition_feature_pps_less_than(), False),
        ("IdentifierLabelCorrelation", IdentifierLabelCorrelation().add_condition_pps_less_or_equal(), False),
    ]


def main(case: Path) -> None:
    meta = json.loads((case / "meta.json").read_text())
    frame = pd.read_csv(case / "data.csv")
    split = frame.pop("__split__")
    if meta.get("time_col"):
        frame[meta["time_col"]] = pd.to_datetime(frame[meta["time_col"]])
    kwargs = {"label": meta["label"], "cat_features": meta.get("text", [])}
    if meta.get("time_col"):
        kwargs["datetime_name"] = meta["time_col"]
    train, test = Dataset(frame[split == "train"], **kwargs), Dataset(frame[split == "test"], **kwargs)
    results = []
    start = time.time()
    for name, check, pair in checks():
        datasets = [("train-test", (train, test))] if pair else [("train", (train,)), ("test", (test,))]
        for where, args in datasets:
            entry = {"check": name, "on": where}
            try:
                result = check.run(*args)
                entry["conditions"] = [{"passed": bool(c.is_pass()), "details": str(c.details)}
                                       for c in result.conditions_results]
                if name == "FeatureLabelCorrelation":    # per-feature PPS, so the flagged columns can be named
                    entry["value"] = {str(k): float(v) for k, v in dict(result.value).items()}
            except Exception as error:  # a check that does not apply (no date column, ...) reports why
                entry["error"] = f"{type(error).__name__}: {error}"[:300]
            results.append(entry)
    import deepchecks
    out = {"version": deepchecks.__version__, "seconds": round(time.time() - start, 2), "results": results}
    (case / "deepchecks.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
