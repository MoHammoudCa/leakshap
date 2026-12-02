# Changelog

## [Unreleased]

### Changed
- Bootstrap intervals for one split are now BCa (bias-corrected and accelerated, as in SciPy) instead of
  percentile, with 2,000 rounds by default. The acceleration comes from a jackknife that leaves out one unit
  (row or group) at a time without retraining, or one of 1,000 blocks of units above 1,000 units. One rule
  decides where BCa is used: a number based on fewer than 10 units (counted in the test sets it is computed
  on: the leaky test set for the leaky score, the corrected one for the corrected score, both for the
  inflation, every combination of fixes for a Shapley value) gets a percentile interval and a note, matching
  the warning for fewer than 10 groups. BCa also falls back to percentile, with a note, when every round is
  on one side of the observed value or when leaving a unit out makes a score impossible to compute. Each
  interval's method is recorded (`ci_methods` in `report.json`) and named in the summary and the GUI. The
  interval pooled over seed repeats stays percentile. On Parkinson's (9 patients left in the corrected test
  set) the leaky score uses BCa and the other single-split intervals stay percentile.
- For classification, the bootstrap draws each class separately, so every round keeps both classes and their
  observed counts and no round is lost for lack of a class. Units holding several classes form their own
  stratum.
- The oversampling detector was rebuilt (`OversamplingDetector`). Before, it missed SMOTE in files rounded
  to 4 or 3 decimals, flagged clean iris as oversampled, and found about 80% of the synthetic rows. Now:
  - each column's stored precision sets how far a row may sit from the line between two others, so
    rounded files work;
  - parents are searched the way SMOTE builds rows (a row's nearest rows, then their nearest rows), in
    passes that look further when synthetic rows crowd around their parents;
  - a class counts as oversampled only when its hits beat two measured chance rates (the least affected
    class and the same class with its columns shuffled) by a one-sided binomial test, with at least
    10 hits. Outcomes are detected, no sign, after the split (correct, not a leak) and cannot assess;
  - `allow_extrapolation` (off) also accepts rows placed beyond a parent, as SVM-SMOTE does.

  On the robustness benchmark it finds 99% of SMOTE, Borderline-SMOTE, ADASYN, SMOTE-NC and SMOTE-Tomek
  rows (96% for SMOTE-ENN) at full precision with no wrong rows, still finds 98% at 2 decimals, raises
  no false alarm on 8 clean datasets or on the LeakBench scenarios without SMOTE, and takes 7 to 8 s for
  33,850 rows.
- The oversampling fix removes every synthetic row and re-applies oversampling to the training rows only
  (main corrected score). Without retraining, it drops synthetic test rows and test rows that are parents
  of synthetic training rows.
- The model info sheet asks the oversampling question as part of Kapoor and Narayanan's L1.2
  (pre-processing, including resampling, done on training data only).
- Text dates in the time column are read explicitly instead of by pandas' automatic guess: the given
  `date_format` if any, otherwise ISO 8601 first, then day/month or month/day as the data shows (a first
  number above 12 means day/month, a second above 12 means month/day). When nothing decides it, dates are
  read month/day as before and the temporal finding carries a note; a column mixing both conventions is an
  input error. Dates with and without a time zone in one column are read in two groups (those without count
  as UTC), so every pandas version gives the same result (pandas 2.3 applied one row's offset to the others),
  and the finding notes the mix.
- GUI tests: with `REQUIRE_GUI_TESTS=1` a missing Tkinter or display fails them instead of skipping them,
  and a failed Tk start is retried up to three times (Windows CI machines sometimes cannot read Tcl's
  init.tcl). CI sets the switch, runs the GUI tests on Ubuntu on a virtual display as well as on Windows,
  and tests Python 3.10, 3.12 and 3.13.

### Fixed
- On pandas 3 every date was 1,000 times too small when turned into seconds (pandas 3 stores dates in
  microseconds, the code assumed nanoseconds), so the temporal detector's `gap` acted 1,000 times larger and
  date features were scaled wrongly. Seconds are now computed at any resolution.
- Confidence intervals were too narrow for grouped data. The bootstrap treated every test row as
  independent, so on Parkinson's (about 150 rows per patient) the single-split interval was +1.70 to +1.88
  while seed repeats ranged from +0.74 to +3.86. It now resamples whole groups (the group column or a
  detected hidden ID) and uses one shared draw for every combination of fixes, so each round is still a
  complete game. With seed repeats, the main interval pools the draws of every repeat, and the
  single-split interval is shown beside it. `quantify(ci_unit=...)` and `--ci-unit` choose rows or groups.
  A warning appears when fewer than 10 groups are left in the corrected test set.
- Coverage runs crashed before any test ran ("cannot load module more than once per process" with numpy 2.5,
  `_NoValueType` errors with older numpy): naming the coverage source as the package `leakshap.core` made
  coverage import numpy early. The source is now the folder `src/leakshap/core` in pyproject.toml, CI and README.

### Added
- `date_format` (such as `%d/%m/%Y`) for the time column: `Audit.detect(date_format=...)`, `--date-format`
  and a "Date format" box in the GUI; recorded in the settings and `reproduce.py`.
- `quantify(ci_method="bca"|"percentile")`, `--ci-method` and an "Interval method" option in the GUI; the
  method and any fallback notes are recorded in `report.json` and `reproduce.py`.
- Warnings when the corrected test set has fewer than 10 rows of the smaller class, or fewer than 30 rows
  and no group column; each states the number.
- `core/resample.py`: a small numpy SMOTE used to re-oversample training rows, with its own random stream;
  `AuditState.resample` asks `fit_predict` to apply it after preprocessing.
- `corrected_without_oversampling`: the corrected score without re-oversampling, reported for comparison
  in `report.json`, the summary and the GUI (not a Shapley player). `report.json` also records the
  oversampling that was re-applied (`oversampling_fix`), and `safe_pipeline.py` re-applies it to the
  training rows.
- `benchmarks/oversampling_robustness.py`: detector robustness across SMOTE variants, rounding,
  transforms, sizes, imbalance, clean datasets and LeakBench scenarios, with the fix checked against an
  oracle.
- Desktop interface (`leakshap-gui` or `python -m leakshap`) built on the standard library's Tkinter: inputs,
  findings with target-proxy confirmation, and results with confidence intervals, Shapley interactions and a
  chart. Long steps run in a background thread with progress and cancel. `gui/controller.py` holds the
  Tkinter-free logic and is unit-tested; the window itself is tested when a display is available.
- `AuditState`, the shared state holding data, split, column roles and the global seed.
- `Finding`, the result object every detector returns.
- Detectors with `detect()` and `fix()`: exact duplicates, near-duplicates, group leakage.
- `suggest_group_columns()` to pre-select likely entity columns.
- Test suite and GitHub Actions CI on Windows and Linux.
- `TemporalLeakageDetector` (time-based re-split with optional gap) and `TargetProxyDetector`
  (single-feature cross-validation on training rows, user-confirmed drops).
- `filter()` on every detector that can work without retraining, for predictions-only mode.
- `core/evaluate.py`: task detection, reference model pipeline, `PredictionSet`, metrics with a
  sign convention so positive inflation always means "the leak made the model look better".
- `core/game.py`: coalitions of fixes, at most one model fit per re-split/feature-drop
  configuration, exact Shapley values, pairwise interaction index, alone and leave-one-out effects.
- `core/errors.py`: `LeakshapError`, `InputError`, `AuditCancelled`.
- `core/uncertainty.py`: coherent bootstrap CIs for the leaky and corrected scores, the inflation and every
  Shapley value; seed repeats; a random-removal baseline with a p-value for predictions-only mode.

- `core/sensitivity.py`: leaky vs correct preprocessing (imputation, scaling, feature selection) with a
  paired bootstrap CI, reported separately from the Shapley game.
- `io/loaders.py`: CSV/TSV/Excel/Parquet loading; split as a column, a file or a list; predictions files
  with `row_id`, `prediction` and optional `score`; clear errors and missing-target warnings.
- `core/audit.py`: the `Audit` class (`from_files`, `detect`, `confirm_proxies`, `quantify`,
  `preprocessing_sensitivity`, `export`) and `AuditResult` with `summary()` and `to_dict()`.
- `io/repro.py`: `report.json`, `environment.txt` (with `pip freeze`), `reproduce.py` and `fixed_split.csv`.
  A test runs the generated `reproduce.py` and checks it reproduces the report.

- Seed repeats (5) run by default in retrain mode, so split-to-split variation is reported next to the bootstrap CI.
- Target-proxy scan pre-screens features with rank AUC or Spearman correlation when there are more than 50.
- `batch_confounding()`: chi-square and Cramér's V check for sites, plates or studies spread unevenly over
  train and test; reported, not fixed (`Audit.detect(batch_col=...)`).
- `chance_score()`: the score of a no-skill model, shown next to the corrected score, with a warning when
  the corrected model is barely better.

- `GameResult.smallest_fix_set()`: the fewest fixes that remove at least 90% of the inflation, shown in the
  summary and saved in `report.json`.

- `HiddenGroupDetector`: finds an unmarked entity ID (one or two discrete columns, e.g. age + sex) when rows
  sharing it are each other's nearest neighbours far more often than chance. Runs when no group column is
  given and re-splits by the hidden key. On Parkinson's telemonitoring without `subject#` it finds age + sex
  (lift 19.1) and keeps all 42 patients on one side of the split.
- `.data` and `.dat` files load as CSV.

- `OversamplingDetector`: finds SMOTE-style synthetic rows (a row on the straight line between two rows of
  its class) that cross the train/test split. The fix removes synthetic training rows made from test rows and
  synthetic test rows made from training rows (new player kind `train_filter`, needs a refit); reviewer mode
  removes only the test rows. A control against the least affected class avoids flagging naturally collinear data.
- Command-line interface: `leakshap DATA --split ... --target ...`, with `--fail-above` for CI pipelines.
- Exports `safe_pipeline.py` (a runnable scikit-learn script on the corrected split) and `model_info_sheet.md`
  (Kapoor and Narayanan's leakage questions, answered from the audit).
- `benchmarks/leakbench.py` (LeakBench): plants duplicates, group overlap, target proxies and pre-split SMOTE
  at known strengths in four public datasets and measures detection, false alarms, ranking, interactions and
  how much one-at-a-time attribution depends on the order. Results in `benchmarks/results/`.

### Changed
- The `gui` extra now only needs matplotlib (for the chart); the interface uses Tkinter's ttk widgets instead
  of customtkinter.
- The bootstrap scores all resamples at once (weighted AUC, accuracy, R², MAE, RMSE) and computes all Shapley
  values with one matrix product: 1,000 resamples take about 0.02 s instead of 8 s. Other metrics fall back to
  scoring each resample.
- Seeds now come from a `numpy.random.SeedSequence` tree with one stream per random step.
- Group re-splits keep class proportions for classification (`StratifiedGroupKFold`).
- Exact-duplicate matching normalises strings and floats; near-duplicate matching only compares
  rows with the same categorical values and never overlaps with exact duplicates.
- States produced by fixes may have an empty test set; their score is undefined (NaN).
- Hidden-group search counts each distinct row once, so exact duplicates no longer look like a hidden ID.
- Hidden-group search requires a nominal key: equal key values must matter at least 4 times more than
  nearby values. This stops smooth measurements (such as image pixels) from being taken for an ID.
- Target-proxy cross-validation is grouped when a group column is given, so group leakage no longer
  inflates the full-model score and hides a proxy.
- Target-proxy check has a third rule: a feature is flagged when it carries at least 90% of the full model's
  skill above chance, so a proxy is caught even when the other features are weak (a 91%-accurate proxy next to
  a full model at 0.94 AUC). It applies only when the full model scores at least 0.80. The finding lists the
  three best single features, and the message asks whether each flagged feature exists at prediction time.
- A corrected score below the no-skill score now gets its own warning ("worse than a model with no skill")
  instead of "barely better"; the Parkinson's case (R² -0.79) now reads correctly.
- `reproduce.py` and `safe_pipeline.py` find the input files relative to their own folder, so an export still
  works after the data and the export folder are moved together; an absolute path is used only when no
  relative one exists (another drive on Windows). `export(folder, copy_inputs=True)` and `--copy-inputs` copy
  the input files into `folder/inputs`, so the folder alone reproduces the audit.
- `leakshap-gui` and `python -m leakshap` say what is missing instead of failing with a traceback: without Tk
  they print how to install it for the operating system; without matplotlib the window opens with a note
  that the chart needs `pip install "leakshap[gui]"`.
