# LeakBench

LeakBench plants leaks of known strength in clean public datasets, audits them with LeakDeflator, and checks the
answers against the known truth: the score of the same data with nothing planted.

```bash
python benchmarks/run_leakbench.py --jobs 2         # the paper configuration -> results/paper/ (about 75 minutes on 2 cores)
python benchmarks/run_leakbench.py --config quick   # synthetic data, 2 seeds, under a minute -> results/quick/
python benchmarks/run_leakbench.py --resume         # continue a run that was interrupted
```

`--jobs N` runs N scenarios at a time (each worker uses one thread). Each finished scenario is saved at once
(`runs.partial.jsonl` in the output folder), so `--resume` only runs what is missing. Tables are always written
in the configuration's order: a resumed or parallel run gives the same numbers as an uninterrupted one. Every
results folder also gets `environment.json`, which records what produced it: the configuration, the Python
and library versions, the operating system, the Git commit (and whether there were uncommitted changes), the
SHA-256 of every dataset file, and the start and end times.

The code is the package `benchmarks/leakbench/`: `datasets.py` (loaders), `plant.py` (clean bases and planted
leaks), `oracle.py` (the true scores), `configs.py` (scenarios and run configurations), `run.py` (one audit),
`engine.py` (a whole configuration), `checks.py` (independent checks of the clean bases), `report.py` (the
summary), `environment.py` (what produced a run) and `cli.py`. Only `results/paper/` is committed; every other
results folder, such as `results/quick/`, is ignored by Git, so a quick run can never overwrite the paper's
results.

## Datasets

| Dataset | Source | Task | Kind | Leak-free split |
| --- | --- | --- | --- | --- |
| breast_cancer | scikit-learn | binary | plain | random |
| digits | scikit-learn | binary (digit >= 5) | plain | random |
| diabetes | scikit-learn | regression (R²) | plain | random |
| synthetic | scikit-learn `make_classification` | binary, 85/15 | plain | random |
| parkinsons | UCI 189, Parkinson's Telemonitoring ([10.24432/C5ZS3N](https://doi.org/10.24432/C5ZS3N)) | regression (motor UPDRS) | entity (patients) | by patient |
| har | UCI 240, Human Activity Recognition Using Smartphones ([10.24432/C54S4K](https://doi.org/10.24432/C54S4K)) | binary (standing vs sitting) | entity (people) | by person |
| bike | UCI 275, Bike Sharing ([10.24432/C5W894](https://doi.org/10.24432/C5W894)) | regression (hourly rentals) | time | by time, between days |
| appliances | UCI 374, Appliances Energy Prediction ([10.24432/C5VC8G](https://doi.org/10.24432/C5VC8G)) | regression (energy use) | time | by time, between days |
| wine | UCI 186, Wine Quality ([10.24432/C56S3T](https://doi.org/10.24432/C56S3T)) | binary (quality >= 7) | plain | random |
| abalone | UCI 1, Abalone ([10.24432/C55C7W](https://doi.org/10.24432/C55C7W)) | regression (rings) | plain | random |

The four scikit-learn datasets need no download. The six UCI files (all CC BY 4.0) are read, unchanged, from the
folder named by the `LEAKBENCH_DATA` environment variable (default `~/.cache/leakdeflator/leakbench`); each
file is checked against its recorded SHA-256 before use, and a missing file gives its download address.
`leakbench/datasets.py` lists the files, checksums, citations and licences. How each dataset is made
leak-free, and every decision taken on the way, is in [`clean_bases.md`](clean_bases.md).

Each run uses 500 base rows (480 on entity datasets: up to 40 entities) with a 75/25 split.

## Planted leaks

| Leak | How | Datasets | Low | High |
| --- | --- | --- | --- | --- |
| Exact duplicates | training rows copied into the test set | all | 10% of the test set | 40% |
| Near duplicates | the same, with noise of 1% of each feature's spread | all | 10% | 40% |
| Group overlap | entity datasets: a random row split instead of the entity split; others: every row repeated with 5% jitter | all | 3 repeats | 8 repeats |
| Hidden groups | a random row split with the entity column removed | entity | - | yes |
| Temporal leakage | a random split instead of the time split | time | - | yes |
| Target proxy | the target plus noise | all | noise 1.5 × sd(y) | 0.4 × sd(y) |
| SMOTE before the split | synthetic minority rows made before the split | classification | half the class gap | the whole gap |

### ID, missingness and target-encoding leaks

These three have their own scenario list (`new_leak_scenarios` in `configs.py`) and their own configurations.
The paper configuration and the tool comparison do not use them, so their data is unchanged.

| Leak | How | Low | High | Control (must not be flagged) |
| --- | --- | --- | --- | --- |
| ID leakage | a `record` column: numbers handed out in the order of the outcome | noise 0.5 in the order | noise 0.05 | numbers in random order |
| Missingness proxy | a `lab` column of noise, empty mostly outside one outcome group | empty for 20% of the group, 80% of the rest | 10% and 92% | 40% and 40% |
| Target encoding | a random category `cat` and `cat_rate`, its average target over all rows | 10 rows per category | 3 rows per category | the average over training rows only |

The outcome group is the class that sorts last, or the upper half of a numeric target. The noise in the record
order is added to the outcome's rank (0 to 1) before numbering. Copies planted as duplicates keep their record
number and their category; the encoding is computed last, on the file as it stands. Each of the three draws
from its own random stream, so adding one to a scenario leaves every other planted leak exactly as it was.

```bash
python benchmarks/run_leakbench.py --config new_leaks_quick           # synthetic data, 2 seeds
python benchmarks/run_leakbench.py --config new_leaks_dev --jobs 2    # seeds 0 to 4: where the rules were set
python benchmarks/run_leakbench.py --config new_leaks --jobs 2        # seeds 100 to 109: where they are judged
```

Each run plants every leak weak and strong, each control, and four combinations (all three together; an
encoding with a group or time leak, where the encoding must be rebuilt after the new split; emptiness with a
target proxy; an ID with duplicates, where the copies share a record number). The summary adds three tables:
detection (by the leak's own check, or by another column check), the controls, and detection as each leak gets
weaker (`leakbench_new_leak_sweep.csv`). The benchmark confirms the planted column whenever any check asks
about it, as it does for the planted proxy.

**Calibration run** (`new_leaks_dev`: seeds 0 to 4, the four built-in datasets, 280 audits; the rules were
set on these seeds, so this is not the judged result):

| Leak | Found, strong | Found, weak | Control flagged | Median recovery error |
| --- | --- | --- | --- | --- |
| ID leakage | 100% alone and with the other two; with duplicates the proxy check catches it instead | 100% | 0 of 20 | 0.000 |
| Missingness proxy | 100% | 85% (missed on diabetes, where the weak level sits at the R² threshold) | 0 of 20 | 0.000 |
| Target encoding | 100% | 100% | 0 of 20 | 0.004 |

No genuine column was flagged by the three checks, on these runs or on the 210 paper-scenario audits of the
same datasets.

**Judged run** (`new_leaks`: seeds 100 to 109, which nothing was set on; the four built-in datasets, 560
audits; `results/new_leaks/`, run on 6 December 2026 at commit `4238d3a`):

| Leak | Found, strong | Found, weak | Control flagged | Median recovery error | Interval holds the truth |
| --- | --- | --- | --- | --- | --- |
| ID leakage | 80 of 80 alone and with the other two; with duplicates the proxy check catches it instead (40 of 40) | 38 of 40 (2 missed on diabetes) | 0 of 40 | 0.000 | 98% |
| Missingness proxy | 120 of 120 | 33 of 40 (missed on diabetes 5 times, on synthetic twice) | 0 of 40 | 0.000 | 92% |
| Target encoding | 120 of 120 | 40 of 40 | 0 of 40 | 0.005 | 100% |

- The judged run agrees with the calibration run: every strong leak is found, the weak missingness leak is
  the one that is sometimes missed (82%, against 85% in calibration), and no control is flagged.
- No genuine column was flagged by the three checks in any of the 560 audits.
- When a weak leak was missed, no other check caught the column either, so it stayed in the model.
- Not from the new checks: the hidden-group check flagged digits in 6 of the 560 audits, one of them a
  clean run (reported inflation 0.010).
- The strength tables in `leakbench_summary.md` show where each check stops seeing its leak.

**On all ten datasets** (the final run, E2: the same configuration on 12 December 2026 at commit `0f5c950`, 1,400
audits; this replaces the table above in `results/new_leaks/`). The rows of the four built-in datasets are
identical to the run above, cell for cell; the six UCI datasets are new (table T4 of the paper):

| Leak | Found, strong | Found, weak | Missed, but another check flags the column | Control flagged | Median recovery error | Interval holds the truth |
| --- | --- | --- | --- | --- | --- | --- |
| ID leakage | 67% (300) | 77% (100) | 80% (123) | 0% (100) | 0.000 | 88% |
| Missingness proxy | 90% (300) | 55% (100) | 0% (75) | 0% (100) | 0.000 | 73% |
| Target encoding | 100% (300) | 100% (100) | – | 5% (100) | 0.010 | 100% |

- ID leakage, strong: found alone and together with the other two new leaks on every dataset, but with duplicates the proxy
  check flags the ID column instead (the same 67% on every dataset). Weak: missed mostly on Appliances (0 of
  10) and Parkinson's (3 of 10).
- Missingness proxy, strong: found everywhere but Appliances (0 of 30). Weak: missed on Abalone, Appliances
  and Parkinson's (0 of 10 each) and Bike (2 of 10). A missed missingness column is not caught by another
  check, so it stays in the model.
- The 5 flagged controls are all Wine's training-only encoding, flagged by the proxy check as a possible
  proxy for the user to review (never dropped); the encoding check itself flags no control.
- No genuine column was flagged by the three checks in any of the 1,400 audits.

The clean twin has none of the planted columns. For an encoding that means the corrected model still has the
category and the rebuilt encoding, two columns of noise the twin does not have, so a small recovery error is
expected there. The control for the encoding uses the plain training average for training rows too. That is
not a leak and is not flagged, but it lowers the score (each training row's value holds its own label, so the
model trusts the column too much). The controls table shows by how much.

Known limit seen here: on digits the hidden-group check sometimes takes the random category together with a
pixel column for a hidden ID (4 of 60 encoding runs on the calibration seeds, and 3 of 10 clean digits files
that only get a random category column, on `main` too). With several hundred tiny groups, one or two chance
matches are enough to pass its threshold. This is separate from the new checks and is not changed here.

## Measurements

- **True inflation (the oracle).** Leaky score minus the score of the scenario's clean twin: the same rows and the
  same leak-free split with nothing planted, scored by the same reference model. Group leaks and hidden groups
  are fixed by a new split, so for them the twin's score is the average over 10 leak-free splits.
- **Recovery and coverage.** Recovery error = reported inflation − true inflation. Coverage = how often the
  interval contains the true inflation, both for the paper's interval (pooled over LeakDeflator's 5 seed
  repeats) and for the single-split interval (BCa or percentile, as recorded).
- **Detection and false alarms**, per leak type, including the clean scenario of every dataset.
- **Clean bases**, checked independently of LeakDeflator (`clean_base_checks.md`).
- **Ranking.** When one leak is planted strong and another weak, the strong one should get the larger Shapley value.
- **Interactions.** The pairwise interaction index for every pair of fixes, and an **interaction experiment**:
  on Parkinson's and Bike, the natural leak (`total_UPDRS`; `casual` and `registered`) is kept and a second leak
  is planted on top, so the true interaction of the two leaks can be compared with LeakDeflator's estimate.
- **Order dependence.** For every order of applying the fixes one at a time, each leak's credit is recorded. The
  largest change, as a share of the total inflation, shows how much a one-at-a-time report depends on the order.
- **Proxy sensitivity.** How often a planted proxy is found as its noise grows.
- **Near-copy sensitivity.** A configuration with `near_sweep` set plants the same near copies at six
  noise levels, from 0.5% to 10% of each feature's spread (the scenarios use 1%), and records the planted
  rows found and the ordinary rows flagged at each (`leakbench_near_sweep.csv`, and a table in the
  summary). The paper configuration does not have it, so its results folder is unchanged.

Results: `results/paper/leakbench_summary.md`, every run in `leakbench_runs.csv`, the proxy sweep in
`leakbench_proxy_sweep.csv`, the clean-base checks in `clean_base_checks.md` and `.csv`, and `environment.json`.

**Detection improvements, judged** (`--config detection`: the paper configuration on seeds 200 to 209, which no
rule was set on, plus the near-copy sweep; `results/detection/`, run on 8 December 2026 at commit `7be85b4`,
83 minutes on 2 cores). The near-copy bar and the regression proxy rule were set on seeds 0 to 9, so for these
two checks the paper configuration's seeds are development material and this run is the judged result.

| | Paper run (old rules, seeds 0–9) | Judged run (new rules, seeds 200–209) |
| --- | --- | --- |
| Target proxy found | 70% (360 runs) | 78% (360) |
| Strong proxy, Parkinson's / Appliances | 13 of 30 / 5 of 20 | 30 of 30 / 18 of 20 |
| Near copies found / flagged outside SMOTE scenarios | 100% / 0.3% | 100% / 0.3% |
| Oversampling found | 86% (100) | 81% (100) |
| Every planted leak found: median error, coverage | 0.002, 93.5% (738) | 0.002, 97.2% (762) |
| All runs with a planted leak: coverage | 84.0% (880) | 89.4% (880) |

Since the final run (E2, 12 December 2026) the paper configuration is also run with the WP9 rules: target proxy
79%, oversampling 86%, coverage 96.2% when every leak is found (770 runs) and 89.5% over all 880. The judged run
above is the paper's result; seeds 0 to 9 stay development material.

```bash
python benchmarks/run_leakbench.py --config detection --jobs 2 --resume    # about 1.5 hours on 2 cores
```

## Notes

- The benchmark confirms only the planted proxy column (and, in the interaction experiment, the natural ones).
  Other flagged features are counted as review flags. In the real workflow the user reviews every flag before
  anything is dropped.
- Inflation on breast_cancer and digits is small because their AUC is already close to 1.

## Tests

- `tests/test_leakbench.py` also covers the three new leaks: each one only adds its own columns and leaves
  the old leaks as they were, the planted strengths are what the table says, each leak is found and measured,
  each control is left alone, and the paper configuration does not pick the new scenarios up.
- `tests/test_leakbench.py` runs planted-duplicate and clean scenarios on synthetic data: the duplicate must be
  found and measured, the Shapley values must add up to the inflation, and the clean run must have no false
  alarms. Same scenario and seed always give the same numbers; resumed and parallel runs give the same table as
  a normal one; no configuration but `paper` writes to `results/paper/`.
- `tests/test_leakbench_data.py` writes small stand-in files with the layout of each UCI file and checks the
  loaders, the clean bases (entities kept whole, time in order, cut between days), where each leak can be
  planted, the oracle (including a case with a known answer: a copy of the target on pure noise inflates the
  AUC by 0.5), the averaged truth, and the independent checks.
- `tests/test_benchmark_fixes.py` covers the three detector problems the first benchmark run exposed:
  1. Exact duplicates were taken for a hidden ID. The hidden-group search now counts each distinct row once.
  2. Image pixels were taken for a hidden ID. A key must now be nominal: equal values must matter at least 4 times more than nearby values.
  3. A proxy was missed when group leakage was also present. The proxy check now uses grouped cross-validation when a group column is given.
- The public datasets exposed four more, each with its own test: calendar columns taken for a hidden ID
  (`tests/test_hidden_groups.py`), a crash when the fixes left no test rows (`tests/test_game.py`), and the proxy
  check guessing the task on its own and crashing on a class with one row (`tests/test_detectors_week2.py`).

The full benchmark is not part of the test suite because of its run time; CI runs the quick configuration.

# Tool comparison

`run_compare.py` runs LeakDeflator next to six other leakage tools on the same cases (WP4b; leakr and BORG
since WP10c). How the cases are built, how each tool is run and what counts as found: `compare/PROTOCOL.md`.

| Tool | Reads | Version |
| --- | --- | --- |
| Deepchecks (tabular checks) | a training and a test table | 0.19.1 |
| Yang et al., ASE 2022 (static analysis) | a Python script | commit `a7d038b` |
| LeakageDetector 2.0 (VS Code extension) | a Jupyter notebook; its pre-built program runs Yang et al.'s analysis | extension 1.1.4 |
| bioLeak (R) | data, metadata and resampling pipelines | 0.4.1 |
| leakr (R) | data and the split | 0.1.0 |
| BORG (R) | data, the split, and the group or time column | 0.3.1 |

```bash
python benchmarks/run_compare.py --config quick               # 13 cases, about 5 minutes
python benchmarks/run_compare.py --config paper --jobs 2      # 322 cases, about 90 minutes on 2 cores
python benchmarks/run_compare.py --config paper --jobs 2 --tools leakr,borg   # add tools to the results
```

`--tools` runs only the named data tools on the same cases and adds their rows to the committed results; the
other tools' rows stay byte for byte as they were (the run checks it), and each row records the SHA-256 of its
case's data.

The tools are installed separately (`compare/setup/`, one script per tool with the exact versions) and found
through environment variables. A tool that is not installed is recorded and skipped.

**Cases.**
- **Planted data:** every LeakBench scenario on the ten datasets, seeds 0 to 2 (294 cases). The data and the
  split are handed over as a user would; a hidden group has no column.
- **Generated scripts:** 28 short scikit-learn scripts (`compare/codegen.py`), each leaky and clean, for leaks
  that live in code: oversampling, scaling or feature selection before the split, the test set used to choose
  a model, a split that ignores groups or time, and copied rows. The data tools get the rows each script
  trained and scored on.

**Rules, fixed before the run** (`compare/categories.py`):
- Each tool's findings are mapped to one leak vocabulary from the tool's own documentation.
- A planted leak counts as found when the tool reports that kind of leak.
- Every tool runs with its default settings.
  - The one exception is bioLeak's permutation test. It shuffles labels without refitting
    (`--bioleak-permutations fixed`), because the refitting default takes about 30 times longer, and the
    test is not used to detect any leak type.
  - bioLeak audits with its own 5-fold cross-validation, as its guide shows.
- LeakDeflator's "possible proxy, please review" flags count as alarms, like the other tools' feature warnings.

**Results** (`results/paper/comparison/`, the final run: all seven tools on 12 December 2026 from commit
`b07eb91`, 61 minutes on 2 cores; table T2 of the paper):
- **Planted data:**
  - LeakDeflator reports the planted kind of leak for every duplicate, near-duplicate, group and time leak, and
    97% of oversampling cases. Hidden groups: 50%. Target proxies: 81% (lenient rule), 79% (strict rule: the
    planted column itself is flagged).
  - Deepchecks has no check for near copies, groups or oversampling (0%); target proxies 63% lenient, 42%
    strict.
  - bioLeak finds copies and oversampled rows, but has no time check (0%); target proxies 81% lenient but 8%
    strict: it flags strong genuine features, rarely the planted one.
- **False alarms on clean data:** LeakDeflator 20% (strong genuine features flagged for review, and one near
  copy in Abalone), Deepchecks 60%, bioLeak 60%, leakr and BORG 0%.
- **Generated scripts:**
  - Yang et al. and LeakageDetector find every code-level leak, with no false alarm. Their results are
    identical on all 28 scripts.
  - LeakDeflator is given the script too, as a user would, since the final run: its script check finds the
    preprocessing, feature-selection and test-reuse leaks of all 9 scripts (before, without the script, 0 of
    9). Its alarms on the clean twins (8 of 14) all come from the data: genuine features flagged as
    possible proxies for review; the script check flags no clean twin.
  - The code tools cannot see split or data leaks. The other data tools cannot see preprocessing, feature
    selection or multi-test leaks.
- **Run to run:** every tool but Deepchecks reports the same as in the earlier runs on every case (LeakDeflator
  where its code is unchanged). Deepchecks' predictive power score is not seeded, so its rates move by up to 3
  points between two runs of the same code (`compare/PROTOCOL.md`, section 4).
- **Inflation:**
  - bioLeak gives an estimate for every group and time case (Delta LSI). It needs the user to build both the
    naive and the guarded pipeline, and it gives no valid interval there, because the two pipelines use
    different folds.
  - It cannot estimate hidden-group leaks, because no group column exists.
  - Only LeakDeflator builds the corrected evaluation itself and splits the inflation between several leaks.
- **leakr and BORG** (added 11 December 2026, WP10c, on the same 322 cases, all checked identical to the
  original run's):
  - leakr 0.1.0's `leakr_audit()` runs no detector as published, so its two detectors in the package are run as
    its README shows (train/test contamination; time, with a time column).
  - Exact copies: leakr 37%, BORG 56%. Both compare whole rows, so they miss copies whose group or time column
    differs; leakr also misses copies when the data has a text column.
  - Known groups: BORG 100%, leakr 0%. Time leaks: both 100%. Near copies, hidden groups, proxies and
    oversampling: 0% for both. No false alarm on clean data for either.

The summary (`comparison_summary.md`) holds the capability matrix (documented and observed), the detection and
false-alarm tables and bioLeak's estimates; every case is in `comparison_runs.csv`, and `environment.json`
records the tool versions and settings.

# Oversampling robustness

`oversampling_robustness.py` stress-tests the oversampling (SMOTE before the split) detector with
imbalanced-learn's oversamplers. imbalanced-learn is needed for this benchmark only; LeakDeflator itself does
not depend on it.

```bash
python benchmarks/oversampling_robustness.py            # 3 seeds, about a minute
python benchmarks/oversampling_robustness.py --quick    # 1 seed, fewer cases
```

| Group | Cases |
| --- | --- |
| Variants | SMOTE, Borderline-SMOTE, ADASYN, SMOTE-NC, SVM-SMOTE, SMOTE-ENN, SMOTE-Tomek |
| Rounding | values stored with 12 down to 1 decimals |
| Transforms after SMOTE | standard, min-max, log |
| Size and shape | 2 to 50 numeric columns, imbalance 1:2 to 1:49, partial fills, 20,000 rows |
| Clean data | iris, wine, breast cancer, digits, an integer grid, lag features, exact derived columns |
| LeakBench | every LeakBench scenario, with and without SMOTE planted |
| Fix | corrected score against an oracle that removes the true synthetic rows |

It reports recall (share of synthetic rows found), precision (share of flagged rows that are synthetic)
and false alarms, scores the acceptance targets of the implementation plan, and draws recall and
precision against the number of decimals stored. Results: `results/paper/oversampling_robustness.md`, every run
in `results/paper/oversampling_robustness.csv`, and `results/paper/oversampling_recall_curve.png` (`--quick` writes
to `results/quick/` instead).

# Checks asked for by the supervisor's review (WP10b)

Dr. Kadry's review of the first report draft asked for five measurements. Each has a script, and its results are
committed:

```bash
python benchmarks/run_leakbench.py --config detection --jobs 2         # also writes the random-removal control
python benchmarks/run_lodo.py --jobs 2                                 # about 40 min: results/lodo/
python benchmarks/run_leakbench.py --config detection_linear --jobs 2  # about 1 hour: results/detection_linear/
python benchmarks/runtime.py                                           # about 25 min: results/runtime/
python benchmarks/false_alarms.py                                      # a few minutes: results/paper/comparison/
python examples/parkinsons/grouped_cv.py                               # about a minute: examples/parkinsons/
python benchmarks/review_assets.py                                     # results/review/review_tables.md
```

- **The change of test rows** (review A1): each LeakBench row records, for the exact and near-copy filters, the
  inflation the filter removed (`effect_*`) and the band of removing as many random unflagged test rows from the
  same predictions, 200 times (`control_*`, `control_low_*`, `control_high_*`); for re-splits, the spread of the
  clean score across the leak-free splits the truth averages (`truth_split_sd`).
- **Leave one dataset out** (A2): `run_lodo.py` records, detection only, the raw numbers the two tuned thresholds
  act on, on seeds 0 to 9 and 200 to 209 (`lodo_raw.csv`; the offline rules must reproduce the detectors'
  decisions, column `reproduced_*`), chooses the near-copy bar and the proxy rule's `alone_min` for each held-out
  dataset on the other nine by the rule in `leakbench/lodo.py`, judges them on the held-out dataset, and audits
  again any judged run whose detection changes (`lodo_summary.md`, `lodo_folds.csv`).
- **A second model family** (A3): `detection_linear` repeats the judged runs with the linear model (Ridge or
  logistic regression) for the audit and the truth.
- **Run time** (A5): `runtime.py` adds leaks one at a time on the synthetic dataset and times audits with the
  tool's defaults.
- **False alarms** (B12): `false_alarms.py` audits again the clean comparison cases that raised an alarm.
- **Few groups** (A4): `examples/parkinsons/grouped_cv.py` checks the corrected score by grouped cross-validation.

# Paper tables and figures

```bash
python benchmarks/paper_assets.py      # under a minute; reads results/paper/, writes results/paper/paper_assets/
```

Builds every table (Markdown and LaTeX) and figure (PDF and PNG) of the paper from the committed results: the
leakage taxonomy against each tool (`compare/taxonomy.py`), the tool comparison, LeakBench detection and recovery,
the detection, oversampling and recovery figures, and the architecture diagram (from `docs/images/architecture.svg`,
where `rsvg-convert` is installed). Nothing in that folder is edited by hand; rebuild it after a new paper run.
`results/paper/paper_assets/README.md` lists each file and its source.

# Script checks next to the other script tools

`run_script_compare.py` runs the script check (`leakdeflator.script`) and six other tools that read Python
code for leaks on the same scripts. None of them is run; they only read.

| Tool | Version | Counts as "found" |
| --- | --- | --- |
| mlguard-lint | 0.1.1 | severity "critical" |
| waldean | 0.6.0 | its flags (its candidates count as "possible") |
| leaklens | 1.3.0 | every finding of its preprocessing analyser |
| demyst | 0.1.0a2 | severity "critical" |
| reproguard | 0.5.2 | severity "critical" or "high" |
| ml-code-smell-detector | 0.1.2 | its "Data Leakage Checker" |

```bash
bash benchmarks/compare/setup/script_tools.sh                      # the six tools and Yang et al.'s files
export LEAKBENCH_SCRIPT_TOOLS=~/leakbench-tools/script
python benchmarks/run_script_compare.py --yang ~/leakbench-tools/script/yang
```

**Scripts.**
- The 84 development scripts (`compare/script_cases.py`). The rules were written against them, so
  LeakDeflator's row there shows coverage, not accuracy.
- The paper's generated scripts (26 of the 28; the copied-rows pair is a leak in the data).
- Yang et al.'s 38 test files, real notebooks with the leaks their own tests expect. This is the outside set.

**Rules, fixed before the run** (`compare/script_tools.py`):
- Each tool's finding is mapped to every rule of ours it could reasonably mean, from the tool's documentation.
- Each tool's strongest level counts as "found", everything weaker as "possible".
- Findings that are not about leakage (no `random_state`, no `stratify`, metric advice) are left out.
- dslinter did not build and scicode-lint needs a GPU; they are described in the plan from their documentation.

**Results** (`results/script_checks/`, run 6 December 2026, rules frozen at `5c80af3`):
- **Development scripts:** LeakDeflator names 48 of 48 certain leaks and flags no clean script at "found".
  mlguard-lint names 20, waldean 12, leaklens 11.
  - At "possible", LeakDeflator also raises a group or time question on 29 of the 32 clean scripts. Those
    scripts set a group-like and a time-like column aside before a random split, and code cannot settle that.
- **The paper's scripts:** LeakDeflator 11 of 11, mlguard-lint and leaklens 8, waldean 6. No tool flags a
  clean script at "found".
- **Yang et al.'s files:** LeakDeflator names 15 of 27 preprocessing leaks (1 false alarm on 5 clean files)
  and 3 of 4 overlap leaks (none on 2). mlguard-lint and waldean name 17 of 27. On real notebooks
  LeakDeflator is level with the other tools, not ahead.
  - `results/script_checks/first_run_notes.md` lists the 12 misses with their causes.

## After the first run: the reader changed, and a second outside set

The first run's misses came from habits of real notebooks, and the reader was changed to follow them
(`results/script_checks/first_run_notes.md`). Yang et al.'s 38 test files are development material since
then. Before the change, a second outside set was fixed with its counting rules
(`results/script_checks/second_set_rules.md`): the 100 notebooks Yang et al. labelled by hand for their paper.

```bash
python benchmarks/run_script_compare.py --yang ~/leakbench-tools/script/yang \
    --sample ~/leakbench-tools/script/crawler --leave-out 2021-09-29-nb_1147
```

**Results** (`results/script_checks/second_run/`, run once on 6 December 2026 at commit `8abb289`):
- **Development:** on the 38 test files the changed reader names 24 of 27 preprocessing leaks (15 before) and
  4 of 4 overlap leaks (3 before). The development scripts are now 96; it names all 58 certain leaks and flags
  none of the 34 clean ones at "found".
- **Second outside set (99 notebooks, one left out as a copy of a test file):** the changed reader and the
  reader of the first run give the same counts. Preprocessing: 12 of 20 leaks named, 7 false alarms on 79
  (waldean 13 and 3, mlguard-lint 11 and 5). Overlap: 4 of 8, 3 false alarms on 91 (the other syntax tools:
  10 to 16 false alarms). Multi-test: 5 of 32 with no false alarm (no other syntax tool names any at its
  strongest level).
- **Yang et al.'s own analysis** is better than every syntax tool on all three kinds: 15 of 20, 7 of 8 and
  18 of 32, with one false alarm in total.
- 13 notebooks have a cell that does not parse; the conversion then gives up on the whole notebook, and it
  counts as nothing named for every tool run here.
- `results/script_checks/second_run_notes.md` says what this means for the paper's claims.

## After the second run: three quick wins (development)

The second run pointed to three changes without a notebook being read: read a notebook around a cell that is
not Python, treat encoders that learn only category names as a possible leak, and count scoring the reader
did not see (`model.evaluate()`, accuracy worked out by hand, `validation_data` of a network). On the same
99 notebooks (`results/script_checks/after_quick_wins/`, commit `3854c42`), now as a development result:
multi-test leaks named 8 of 32 (5 before; 16 with "possible", 11 before), overlap 5 of 8 with 6 false alarms
(4 and 3 before), preprocessing unchanged at 12 of 20 with 6 false alarms (7 before). Yang et al.'s analysis
is still ahead on every kind. `results/script_checks/after_quick_wins_notes.md` has the table.

## The final run (E2)

The final run repeated the script comparison once more from commit `b07eb91` (12 December 2026, with the 99
notebooks; `results/script_checks/final_run/`, table T5 of the paper). Its counts are identical, file for file,
to the run after the quick wins above (`after_quick_wins/`). Because the quick wins were made after the second
run had been seen, the 99 notebooks are development material for them, and the paper says so: preprocessing
12 of 20 (6 false alarms on 79), overlap 5 of 8 (6 on 91), multi-test 8 of 32 (2 on 67), against Yang et al.'s
15, 7 and 18 with one false alarm in total. One notebook could not be converted to Python (13 before the quick
wins).

# The final run (E2, 12 December 2026)

Every number of the paper was produced again in one pass, in the order of *E2 plan v2*, and compared with the
committed results, cell by cell in every column but run time.

| Result | Commit | Against the committed result |
| --- | --- | --- |
| LeakBench `detection` (judged), sweeps, clean bases | `0f5c950` | identical |
| LeakBench `detection_linear` | `0f5c950` | identical |
| Leave one dataset out | `0f5c950` | identical |
| Run times | `0f5c950` | same counts; seconds differ |
| LeakBench `new_leaks` | `0f5c950` | the four built-in datasets identical; six UCI datasets added |
| LeakBench `paper` (seeds 0–9) | `0f5c950` | changed, as expected: the committed run was from 4 December, before WP9 |
| Tool comparison, 7 tools | `b07eb91` | bioLeak, leakr, BORG, Yang et al., LeakageDetector identical; LeakDeflator changed on 19 of 322 cases (9 script cases, 7 proxies after WP9, 3 near copies among oversampled rows); Deepchecks varies run to run |
| Script comparison | `b07eb91` | identical to `after_quick_wins/` |
| Oversampling robustness | `b07eb91` | identical (its summary counts LeakBench runs from the new `paper` run) |
| False alarms, review tables, grouped CV, both examples | `b07eb91` | same results (the false-alarm table's copy of each comparison record now also names the flagged columns; the review tables' run times differ) |

`src/` and `benchmarks/leakbench/` are the same at `0f5c950` and `b07eb91`; between the two, only the comparison
(LeakDeflator gets the script, the code tools get their own Python on PATH) and the paper tables changed.
