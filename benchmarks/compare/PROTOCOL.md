# Protocol of the tool comparison

How the comparison in `results/paper/comparison/` was built and run, so that it can be checked and repeated. It
answers the supervisor's review of Report Draft 1 (point A7: how each tool was run, what counts as "found", how
the cases were built, where the per-case results are). The code is in this folder; the install scripts are in
`setup/`.

## 1. The cases (322)

Every case is a folder with `data.csv` (all rows, plus a `__split__` column saying `train` or `test`) and
`meta.json` (the target, the task, and the group or time column when the case's user would know it).

**294 data cases.** The LeakBench scenarios of the paper run: 10 datasets (four built into scikit-learn or
generated, six from the UCI repository), every scenario that applies to the dataset (clean, one leak, or two to
three leaks together), and seeds 0, 1 and 2. They are built by `leakbench.plant.build`, the same code that builds
the LeakBench runs, so the planted leaks are identical. A hidden group has no group column, so no tool is told
about it; a known group or time column is passed to every data tool that takes one.

**28 code cases.** Fourteen short scikit-learn scripts, each in a leaky version and a clean twin that differ only
in the leak (`codegen.py`): oversampling before the split, preprocessing or feature selection fitted on all
rows, the test set reused to choose a model, a split that ignores groups or time, and copied rows. The code tools
read the script; the runnable version of the same script saves the rows the model was trained and scored on,
and those rows are the case's `data.csv` for the data tools.

**Rebuilt identically.** The case folders are not committed (they are large); they are rebuilt on demand in
`results/_compare_cases/`. Since WP10c every result row records the SHA-256 of its case's `data.csv`
(`case_sha256` in the `detail` column). The cases built for leakr and BORG (WP10c, 11 December 2026) were
compared with cases built by the code of the original run (commit `3d053ee`): all 322 are byte-identical.

## 2. How each tool is run

Every tool runs with its default settings, as its own documentation shows for the situation of the case (a
given dataset with a given split, or a script). What each tool is given beyond the data and split is the same
for all: the target, and the group or time column when the case's user would know it.

| Tool | Version | Input | How it runs |
| --- | --- | --- | --- |
| LeakDeflator | this repository | data, split, group or time column; on the 28 script cases also the script (since E2) | `Audit.from_files(..., script=...).detect()`, seed 0; detection only (no score); the script check's rules count by `SCRIPT_RULES` in `run.py` |
| Deepchecks | 0.19.1 | the training and test rows as two `Dataset`s | the leakage checks of its default suites, with their default conditions (`tools/deepchecks_runner.py`) |
| Yang et al. | commit `a7d038b` | the script | its static analysis on the command line (`python -m src.main script.py -o`) |
| LeakageDetector | 2.0 (extension 1.1.4, `b296a02`) | the script | its pre-built analysis program, the one its VS Code extension calls |
| bioLeak | 0.4.1 (`55a2193`) | all rows (the split is not used) | see below |
| leakr | 0.1.0 (tag `v0.1.0`) | data and split | see below |
| BORG | 0.3.1 (tag `v0.3.1`, `704be8a`) | data, split, group or time column | `borg(data, train_idx, test_idx, target, groups, time)`: validation mode |

**bioLeak's pipelines.** bioLeak audits a resampling pipeline rather than a given split, and the user writes that
pipeline in R. The adapter (`tools/bioleak_audit.R`) writes the pipeline that bioLeak's own guide shows for a
dataset whose rows may leak: 5-fold row-wise cross-validation on all rows of the case (`make_split_plan` with
`group = "row_id"`), the learner glmnet (`fit_resample`), then `audit_leakage()` with the features as the
reference. Defaults everywhere except one documented option: its permutation test shuffles the labels without
refitting (`perm_refit = FALSE`), because the default refits up to 200 times per case (about 30 times slower) and
the permutation test is not used to find any leak type. Its inflation estimate (`delta_lsi`) compares this naive
pipeline with the guarded one its guide builds from a known group column (grouped folds) or time column (time
series folds); it is run on the cases with a split leak where such a column is known.

**leakr.** In version 0.1.0 as published, `leakr_audit()` runs no detector, even with its defaults: its registry
finds none, because the target-leakage and duplication detectors are in `R/detectors/`, a sub-folder that R does
not build into the package. The adapter records what `leakr_audit()` returns (nothing on every case), then runs
the two detectors that the package does contain, as its README shows them with `run_detector()`: the train/test
detector (`new_train_test_detector()`, default threshold) on every case, and the temporal detector
(`new_temporal_detector(time_col)`, default lookahead window) when the case's user knows the time column. Two
behaviours of the published code show in the results: the train/test detector hashes the training and the test
rows after formatting each part separately, so when the data has a text column, identical rows hash differently
and are not found (wine); and its temporal detector raises its own count when the test set has exactly 5 or 50
rows (a rule left for its tests). No case it runs on has such a test set (the smallest has 103 rows).

**BORG.** BORG stops with an error when the training and test indices overlap, when a group is on both sides or
when test rows predate training rows ("BORG HARD VIOLATION"); the adapter records that message as BORG's finding.
Otherwise it returns its risks (type, severity, description), which are recorded.

**Installing.** `setup/` has one script per tool (`deepchecks.sh`, `yang.sh`, `leakagedetector.md`, `bioleak.sh`,
`leakr_borg.sh`). R and the R packages' dependencies come from conda-forge; bioLeak, leakr and BORG from their
GitHub sources at the commits above. The versions a run used are written to `environment.json`.

## 3. What counts as "found"

Each adapter maps its tool's findings to one vocabulary (`categories.py`): overlap, oversampling, group, time,
proxy, preprocessing, multi_test, other. The mapping is in each adapter's docstring and was written from the
tool's documentation (and, for leakr and BORG, its source at the tag) **before** the tool's first run on the
cases; it was not changed after seeing results.

A planted leak counts as found when the tool reports a category that `ACCEPTED` in `categories.py` lists for it
(for example, a known group leak is found by "group" or "overlap", because a shared entity shows up as nearly
identical rows). A finding counts at any severity the tool gives it. A false alarm is any reported category on a
case with nothing planted (the 30 clean data cases and the 14 clean script twins).

**Target proxies, two rules.** Lenient: any flagged feature counts in a case with a planted proxy. Strict (since
the final run, E2): only the planted column itself counts; each data tool's adapter records the columns it flags
(`proxy_columns`), and `found_proxy_strict` says whether the planted one is among them.

**LeakDeflator's script check.** Since the final run, LeakDeflator also gets the script on the 28 script cases, as
a user would give it, and the rules it reports count by a mapping fixed before that run (`SCRIPT_RULES` in
`run.py`): S1, S2, S3, S6 and S7 preprocessing; S4 and S5 oversampling; S11 test-set reuse; S12 group; S13 time;
S14 proxy; S16 overlap; any other rule "other". A rule counts at either of its levels (found or possible).

## 4. Where the results are

| File | What it holds |
| --- | --- |
| `results/paper/comparison/comparison_runs.csv` | one row per case and tool: status, planted leaks, reported categories, found per leak, seconds, and the tool's raw output (`detail`, JSON) |
| `results/paper/comparison/comparison_summary.md` | the capability matrix, detection per planted leak, false alarms by what was reported, the script cases, bioLeak's inflation estimates |
| `results/paper/comparison/environment.json` | versions, settings, Git state and run times; `added` lists tools added to the run later |
| `results/paper/paper_assets/T1_taxonomy.*`, `T2_comparison.*` | the paper's tables, built from the rows above by `paper_assets.py` |

**When each tool was run.** All seven tools together, in the final run (E2, 12 December 2026, commit `b07eb91`,
61 minutes on 2 cores; `environment.json`). Before that: LeakDeflator, Deepchecks, Yang et al., LeakageDetector
and bioLeak on 5 December 2026 (WP4b), leakr and BORG on 11 December 2026 (WP10c, `--tools leakr,borg`).

**Run to run.** bioLeak, leakr, BORG, Yang et al. and LeakageDetector report the same on every case in the final
run as before; LeakDeflator differs only where its code changed (the script check, the WP9 proxy rule, the
near-copy bar). Deepchecks does not repeat itself: its predictive power score (PPS) is not seeded, so a
feature's score moves by a few hundredths between two runs on the same data (0.756 to 0.797 on one case), and
features near the 0.8 condition pass in one run and fail in the next. Two complete runs from the same code
differ on 39 of 322 cases in what Deepchecks reports; its rates in the comparison table move by up to
3 percentage points (target proxy 62% and 63%, false alarms on clean data 63% and 60%). The committed run is
the later of the two; the earlier one, made before the fix for the code tools above, is not kept.

## 5. What this comparison cannot show

- Each tool runs with its defaults; a user who tunes a tool may get more out of it.
- Deepchecks' counts carry a run-to-run spread of a few points (section 4).
- Yang et al.'s analysis and LeakageDetector read a script's imports with their own Python 3.8 environment,
  which has the scripts' libraries; with a Python that lacks them, both miss the oversampling scripts
  (`tools/yang.py`).
- The cases are planted leaks of the kinds LeakDeflator was designed for; leaks only the code tools can see
  (preprocessing, test-set reuse) are covered by 9 script cases only.
- bioLeak and BORG answer a different question in their main use (how to resample, how to split); here they are
  run on the question of the comparison: does this data and split leak.
- leakr is the published version 0.1.0; the checks its documentation describes but its package does not contain
  are not run, and the results say what the package does, not what its documentation promises.
