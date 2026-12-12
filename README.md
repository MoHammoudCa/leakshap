# LeakDeflator

**How much did data leakage inflate your score, and which leak caused it?**

LeakDeflator audits a dataset and its train/test split for data leakage. It fixes each leak it finds, re-scores the model, and splits the inflation between the leakage types with Shapley values. It works from files alone, so it can audit work done in any language or tool, and its desktop interface needs no programming.

> Status: early development (v0.1.0.dev0). The detectors, the re-scoring engine, the Shapley game with pairwise interactions, bootstrap confidence intervals, file loading, reproducible reports, reviewer mode, the command line and the desktop interface are in place.

**New here?** The [user guide](docs/README.md) explains everything in the desktop window, with screenshots, for
people who do not program. The [examples](examples/README.md) are two real cases with their results.

**Working on the project?** Start with the [roadmap](ROADMAP.md): what is done, what comes next, and how the
authors work.

## Installation

```bash
pip install leakdeflator            # core library (not on PyPI yet)
pip install "leakdeflator[gui]"     # with the desktop interface
```

For development:

```bash
git clone https://github.com/leakdeflator/leakdeflator.git
cd leakdeflator
pip install -e ".[dev,gui]"
pytest --cov=src/leakdeflator/core       # on Linux without a screen: xvfb-run -a pytest --cov=src/leakdeflator/core
```

GUI tests skip on a machine without Tkinter or a screen. Where they must run (CI, before a pull request),
set `REQUIRE_GUI_TESTS=1`: a missing Tkinter or screen then fails the tests instead of skipping them.

## Desktop interface

```bash
pip install "leakdeflator[gui]"
leakdeflator-gui              # or: python -m leakdeflator
```

The window uses Tk, which comes with Python on Windows and macOS (python.org installers). On Linux you may
need to add it first, for example `sudo apt install python3-tk`.

The window follows the audit in three steps, listed down its left side:

1. **Set up**: three questions. Where the data is, how it was split (a column, or a separate file with
   `row_id` and `split`), and which column the model predicts, with the column that says which rows belong
   together if there is one. A button turns the audit into a review of someone else's result (then type the
   reported score and its metric), another adds a predictions file (`row_id`, `prediction`, optional `score`)
   to score that model without retraining, or the script to read. The time, row-ID and batch columns and the
   settings of the analysis are under *Advanced options*.
2. **What we find**: one panel per leak found, with what was seen and how many rows or features it concerns.
   The flagged columns are ticked inside the panel of the leak that flagged them: tick the ones you confirm
   are not available at prediction time.
3. **The answer**: the inflation in one sentence, then the leaky and corrected scores with 95% confidence
   intervals (whole patients or users are resampled when there is a group column, each class is drawn
   separately for classification, and seed repeats are pooled in; the single-split interval is BCa by
   default, or percentile for a number based on fewer than 10 patients or rows, and the pooled one is
   percentile), one bar per leak with its Shapley share and interval, how pairs of leaks combine, and buttons
   to run the preprocessing check and export `report.json`, `reproduce.py`, `fixed_split.csv`,
   `safe_pipeline.py`, `model_info_sheet.md`, `cleaned_data.csv` and `removed_rows.csv` (plus the reviewer
   report in a review). A review opens with the reproduction verdict and the estimand.

Long steps run in the background and can be cancelled. The [user guide](docs/README.md) walks through each step
with screenshots.

## Quick start

```python
from leakdeflator import Audit

audit = Audit.from_files(
    "data.csv", split="split.csv", target="y",
    group_col="patient_id", id_col="row_id", seed=42,
)
for finding in audit.detect():          # no model training here
    print(finding.message)
audit.confirm_proxies([])               # the flagged columns you decide to drop (none here)
result = audit.quantify()               # every combination of fixes + bootstrap CIs (BCa, 2,000 rounds)
print(result.summary())
audit.export("out/")                    # report.json, reproduce.py, fixed_split.csv, cleaned_data.csv, ...
```

`split.csv` has two columns, `row_id` and `split` (`train` or `test`). Add
`predictions="preds.csv"` (columns `row_id`, `prediction`, optional `score`) to score a model's
predictions without retraining it.

From the command line:

```bash
leakdeflator data.csv --split split.csv --target y --group patient_id --out results/
leakdeflator data.csv --split split.csv --target y --fail-above 0.02   # exit code 1 in CI if inflated
leakdeflator data.csv --split split.csv --target y --ci-method percentile   # percentile instead of BCa
```

## Reviewing someone else's results

A reviewer usually has the authors' data, their split and the score their paper reports, and sometimes their
predictions. `Audit.review` takes the reported score as written and says what the numbers describe (the
estimand):

```python
from leakdeflator import Audit

audit = Audit.review(
    "data.csv", split="split.csv", target="y",
    reported="0.97", reported_metric="auc",      # as the paper writes it; 97% also works
    predictions="their_predictions.csv",         # optional
)
audit.detect()
audit.confirm_proxies(["lab_result"])            # proxies you judge unavailable at prediction time
result = audit.quantify()
audit.proxy_side_check()                         # with predictions: the proxies, on a stand-in model
print(result.summary())
audit.export("review/")                          # adds reviewer_report.md and .html, copies the inputs
```

| You have | Estimand | What the corrected score is |
| --- | --- | --- |
| Their predictions | reviewer-filter | Their predictions on the test rows that survive the fixes (no retraining) |
| No predictions | reviewer-surrogate | A stand-in model trained on their split, then on the corrected split; not their model |

With their predictions, the reproduction check compares the reported number (with its rounding range: 0.97
covers 0.965 to 0.975) with the score reproduced from the predictions and its 95% interval. If they do not
overlap, "could not be reproduced" comes first, and the rest of the analysis is about the predictions you
were given. Fixes that need retraining (dropping a target proxy, an ID column or a missingness proxy) cannot
be applied to their predictions, so the confirmed columns get a separate check on a stand-in model, outside
the Shapley shares. A target encoding computed with the test rows is reported there too; to measure it, run
the review without the predictions file. When the fixes remove
every test row (for example a random split of repeated measures, where every patient is on both sides), the
corrected score cannot come from their predictions; a review without predictions estimates it with a
stand-in model.

The export holds `reviewer_report.md` and a one-page `reviewer_report.html`, the input files (copied into
`inputs/` and checked against their SHA-256), `cleaned_data.csv`, `removed_rows.csv` and a `reproduce.py`
that re-runs the review from the folder alone. From the command line:

```bash
leakdeflator data.csv --split split.csv --target y --predictions their_predictions.csv \
    --reported 0.97 --reported-metric auc --drop-proxies lab_result --out review/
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
| Oversampling before the split | SMOTE-style synthetic rows whose parents are on the other side | Remove those synthetic rows, then oversample the training rows only |
| ID leakage | A record-number column, one of the features, predicts the target | Drop the columns you confirm |
| Missingness proxy | Whether a cell is empty predicts the target (a test ordered only for suspected cases) | Drop the columns you confirm |
| Target encoding before the split | A column holds the average target per category, computed with the test rows included | Rebuild it from the training rows (or drop it if the category column is not in the file) |

Three checks ask before anything is dropped: target proxies, ID columns and missingness proxies. Each lists
its columns with the reason, and only the ones you confirm (`confirm_proxies`, the tick boxes in the window,
`--drop-proxies` on the command line) are removed. A column is explained once: an encoding is not also
reported as a proxy. The row-ID column you name yourself is never a feature; if it predicts the target, the
ID finding says so, because a model of yours that used it would be inflated.

The target-encoding check recognises the plain average per category. Smoothed, leave-one-out and ordered
encodings do not match it and are not found.

## Leaks in the code

Some leaks leave no trace in the data file: a scaler fitted before the split, features selected on all rows,
a test set used to pick the model. Give LeakDeflator the script or notebook that produced the result and it
reads the code for them. The code is parsed, never run, and it stays on your computer.

```python
audit = Audit.from_files("data.csv", split="split.csv", target="y", script="train.py")
audit.detect()
for linked in audit.script_findings:
    print(linked.finding.line, linked.finding.title, linked.evidence)
```

On the command line it is `--script train.py`; in the window it is the field "Script or notebook". A script
can also be checked on its own, with no data: `python -m leakdeflator.script train.py`.

| Rule | Leak in the code |
| --- | --- |
| S1 | A scaler, imputer, vectorizer or PCA fitted before the split (an encoder that learns only category names: possible) |
| S2 | Feature selection before the split |
| S3 | Preprocessing fitted once, then cross-validation |
| S4 | Oversampling or undersampling before the split, or outside the cross-validation pipeline |
| S5 | Resampling applied to test rows |
| S6 | Features built from statistics of all rows (`fillna(X.mean())`, group averages, quantile bins) |
| S7 | Target encoding computed with the test rows |
| S8 | A transformer fitted again on test rows |
| S9 | A model scored on rows it was trained on |
| S10 | No separate test set: the score that chose the model is reported |
| S11 | Test rows used to choose a model, a setting, a threshold or the stopping point |
| S12 | A random split although the rows belong to groups |
| S13 | A shuffled split of time-ordered data |
| S14 | The target, or a column computed from it, among the features |
| S15 | An identifier kept as a feature |
| S16 | Rows copied or augmented before the split |

Each finding gives the line (the cell and line for a notebook), the reason and the fix. A finding is "found"
when the code shows the leak, and "possible" when code alone cannot settle it. S12, S13 and S15 start as
possible: a dropped column named `patient_id` may or may not be a group. The data settles it. If its values
have rows on both sides of the split the finding becomes found, and if every row has its own value it is
dropped. When the code and the data show the same leak, the report gives one finding with both kinds of
evidence; a leak only the code can show is marked "code only".

**How much did it change the score?** For S1, S2 and S3, an audit that retrains its model (no predictions
file) also measures the leak. It runs a step of the same kind both ways on your data, fitted too early as the
script did and fitted on the training rows only, and reports both scores and their difference with a 95%
interval:

```text
! line 12: Feature selection before the split (code only). SelectKBest selects features on all rows, ...
    Measured with the tool's own model (SelectKBest keeping 20 of 200 features, test rows): roc_auc 0.669
    with the step fitted too early, 0.392 fitted correctly, a difference of +0.277 (95% interval +0.106 to +0.419).
```

- Your script is not run. The tool's own steps stand in for yours: its imputation and scaling for a scaler
  or an imputer, `SelectKBest` for any feature selection, `PCA` for a reduction. A step with no stand-in
  (a text vectorizer, an encoder) is reported as not measured.
- For S3 the two scores are 5-fold cross-validation scores on the training rows.
- The number shows the size of the leak on this data with the tool's model. Your own model may react more or
  less. The default model is built from trees, which scaling cannot change; `quantify(model="linear")` shows
  what scaling does to a linear model.
- The numbers are in `report.json` (`script.findings[].effect`), the reviewer report and the window.
  `audit.script_effects` holds them, and `quantify(measure_script=False)` skips the measurement.

Script findings are reported, not fixed: the fix is in your code, and LeakDeflator does not change it. They
take no share of the inflation. Pipelines, cross-validation helpers, fold loops, helper functions in the same
file and hand-made splits (by mask, by position, by date) are followed. Code spread over several files, deep
learning data loaders and R scripts are not. In a notebook, a cell that is not Python (shell commands,
another language, half-written code) is skipped, and the result says which cells were.

## Benchmark

**LeakBench** (`benchmarks/run_leakbench.py`) plants leaks of known strength in 10 public datasets and compares
what LeakDeflator reports with the truth, measured on a leak-free twin of each case. Over 1,040 audits on seeds
that no detection rule was set on, it found every planted exact or near duplicate, group leak and temporal leak,
81% of oversampling, 78% of target proxies and 50% of hidden groups. When every planted leak was found, the
median error of the estimated inflation was 0.002 and its 95% interval contained the truth in 97.2% of runs
(89.4% over all runs with a planted leak).

**The tool comparison** (`benchmarks/run_compare.py`) runs LeakDeflator next to Deepchecks, Yang et al.'s static
analysis, LeakageDetector, bioLeak, leakr and BORG on 322 cases, including generated scripts with code-level
leaks (`benchmarks/compare/PROTOCOL.md`).

See `benchmarks/README.md`, `benchmarks/results/detection/leakbench_summary.md` and
`benchmarks/results/paper/comparison/comparison_summary.md`. `python benchmarks/paper_assets.py` builds the
paper's tables and figures from these results into `benchmarks/results/paper/paper_assets/`.

## License

MIT. See [LICENSE](LICENSE).

## Citation

See [CITATION.cff](CITATION.cff).
