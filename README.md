# leakshap

**How much did data leakage inflate your score, and which leak caused it?**

leakshap audits a dataset and its train/test split for data leakage. It fixes each leak it finds, re-scores the model, and splits the inflation between the leakage types with Shapley values. It works from files alone, so it can audit work done in any language or tool, and its desktop interface needs no programming.

> Status: early development (v0.1.0.dev0). The detectors, the re-scoring engine, the Shapley game with pairwise interactions, bootstrap confidence intervals, file loading, reproducible reports, the command line and the desktop interface are in place.

## Installation

```bash
pip install leakshap            # core library (not on PyPI yet)
pip install "leakshap[gui]"     # with the desktop interface
```

For development:

```bash
git clone https://github.com/MoHammoudCa/leakshap.git
cd leakshap
pip install -e ".[dev,gui]"
pytest --cov=src/leakshap/core       # on Linux without a screen: xvfb-run -a pytest --cov=src/leakshap/core
```

GUI tests skip on a machine without Tkinter or a screen. Where they must run (CI, before a pull request),
set `REQUIRE_GUI_TESTS=1`: a missing Tkinter or screen then fails the tests instead of skipping them.

## Desktop interface

```bash
pip install "leakshap[gui]"
leakshap-gui              # or: python -m leakshap
```

The window uses Tk, which comes with Python on Windows and macOS (python.org installers). On Linux you may
need to add it first, for example `sudo apt install python3-tk`.

The window follows the audit in three tabs:

1. **Inputs**: choose the data file, the split (a column or a separate file with `row_id` and `split`),
   the target and, if you have them, the group, time, row-ID and batch columns. Add a predictions file
   (`row_id`, `prediction`, optional `score`) to audit your own model without retraining.
2. **Findings**: what each detector found. Tick the flagged target proxies you confirm are not available at
   prediction time.
3. **Results**: the leaky and corrected scores with 95% confidence intervals (whole patients or users are
   resampled when there is a group column, each class is drawn separately for classification, and seed repeats
   are pooled in; the single-split interval is BCa by default, or percentile for a number based on fewer than 10
   patients or rows, and the pooled one is percentile), each leak's Shapley
   share with its interval, how pairs of leaks combine, a chart, and buttons to run the preprocessing check and export
   `report.json`, `reproduce.py`, `fixed_split.csv`, `safe_pipeline.py` and `model_info_sheet.md`.

Long steps run in the background and can be cancelled.

## Quick start

```python
from leakshap import Audit

audit = Audit.from_files(
    "data.csv", split="split.csv", target="y",
    group_col="patient_id", id_col="row_id", seed=42,
)
for finding in audit.detect():          # no model training here
    print(finding.message)
audit.confirm_proxies([])               # your decision on any target-proxy flags
result = audit.quantify()               # every combination of fixes + bootstrap CIs (BCa, 2,000 rounds)
print(result.summary())
audit.export("out/")                    # report.json, environment.txt, reproduce.py, fixed_split.csv
```

`split.csv` has two columns, `row_id` and `split` (`train` or `test`). Add
`predictions="preds.csv"` (columns `row_id`, `prediction`, optional `score`) to audit
someone else's model without retraining it (reviewer mode).

From the command line:

```bash
leakshap data.csv --split split.csv --target y --group patient_id --out results/
leakshap data.csv --split split.csv --target y --fail-above 0.02   # exit code 1 in CI if inflated
leakshap data.csv --split split.csv --target y --ci-method percentile   # percentile instead of BCa
```

## Leakage types

| Type | Detected by | Fix |
| --- | --- | --- |
| Exact duplicates | Row hashes of the features shared by train and test | Drop the test copies |
| Near-duplicates | Test rows far closer to a training row than training rows are to each other | Drop the near copies |
| Group leakage | The same entity (patient, user, ...) in both splits | Re-split by group |
| Temporal leakage | Test rows older than some training rows | Re-split at a time cutoff |
| Target-proxy features | One feature alone predicts the target almost perfectly | Drop the features you confirm |
| Hidden groups | Columns such as age + sex act as an unmarked entity ID | Re-split by that key |
| Oversampling before the split | SMOTE-style synthetic rows whose parents are on the other side | Remove those synthetic rows |

## Benchmark

`benchmarks/leakbench.py` plants leaks of known strength in four public datasets and checks what leakshap reports
against the truth. Over 190 audits, planted duplicates, group overlap and strong proxies were always found, with no
false alarms on runs where they were not planted. See `benchmarks/README.md` and `benchmarks/results/leakbench_summary.md`.

## License

MIT. See [LICENSE](LICENSE).

## Citation

See [CITATION.cff](CITATION.cff).
