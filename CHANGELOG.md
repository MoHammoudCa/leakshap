# Changelog

## [Unreleased]

### Added
- The final run (E2, 12 December 2026): every result of the paper produced again, LeakBench from `0f5c950` and
  the comparison and the rest from `b07eb91` (the same `src/` and `benchmarks/leakbench/`), and compared with
  the committed results; the table is in `benchmarks/README.md` ("The final run"). `new_leaks` now covers all ten
  datasets (1,400 audits).
- The strict proxy rule in the tool comparison: each data tool's adapter records the columns it flags
  (`proxy_columns`), and a target proxy counts as found under the strict rule only when the planted column is
  among them (`found_proxy_strict`, a row of table T2).
- In the comparison, LeakDeflator also gets the script on the 28 script cases, as a user would; its script
  check's rules count by a mapping fixed before the run (`SCRIPT_RULES`).
- Paper tables T4 (the new leaks' judged run) and T5 (the script check next to the other script tools);
  T3 and the LeakBench figures come from the judged run (`results/detection`).

### Fixed
- Yang et al.'s analysis and LeakageDetector run with their own Python first on PATH: their Pyright fork reads a
  script's imports with the `python` on PATH, and without imbalanced-learn there both missed the oversampling
  scripts.
- Table T5 read the second level's header as a row; it is now one table with the level as its first column.

- In a review, the boxes for the reported score and its metric were not shown in the window (since #27): the
  row had no width of its own, so its fields were never laid out.

### Changed
- The desktop window, the low items of the review of 10 December 2026 (*Window review fixes plan v3*); no
  number changes, and `AuditResult.summary()`, the command line and the exported files keep their wording:
  - the side panel of the first step says who is audited and which answers are still missing, instead of
    repeating the form; the reported score says how to write it ("e.g. 0.80 or 80%");
  - a mistake in the form is written in red under its question (no pop-up), and closing the window while a
    step runs asks first;
  - a check's sentence is tidied for display, in the window and in `report.html`: "1 feature predicts", "1,199
    test rows", and no advice that the "Your call" box repeats;
  - the preprocessing button says what it does, and why it is off when predictions are scored;
  - the copied summary opens with the page's title and uses the page's names for leaks and the metric; after
    an export, **Open the report's folder** shows where it was saved;
  - opening a step sets the status line to what that step waits for;
  - a question's heading goes onto a second line in a narrow window; at the smallest size "How was it split
    into training and test rows?" had lost its question mark;
  - the bars of smaller leaks, the bar of a fix that raised the score and the outlines of quiet buttons and
    empty tick boxes are darker, to reach 3:1 against what they sit on.
- The desktop window, after a review of its use (10 December 2026, *Window review fixes plan v1*); no number,
  export or command-line output changes:
  - the mouse wheel scrolls the page and no longer changes a drop-down or a number box under the pointer
    (scrolling over the target could switch it to another column);
  - a data path typed or pasted into the box is read when the box loses focus, and **Look for leaks** reads it
    first if it was not read;
  - changing an answer after the checks clears the findings and the answer built on the old one, and locks those
    steps; changing a setting of the measurement clears only the answer; a result that comes back after its
    answers changed is not shown;
  - columns flagged for the user's call (target proxies, ID columns, telling empty cells) are tagged **Check**
    and counted apart from the leaks found ("We found 1 leak and 1 column to check");
  - the answer's title leads with the score once the leaks are fixed ("With the leaks fixed, the score drops
    to 0.81", or "...the model is no better than guessing"), and the line under it says how much better the leaks
    made it look;
  - warnings that change what the numbers mean (too few test rows or groups, a model no better than one with no
    skill) are shown in a box right under the three numbers;
  - the window opens no larger than the screen (on a 1366x768 laptop, 1180x668), and the answer's number moves
    under its words instead of being cut off at the smallest size.
- The desktop window, the medium items of the same review (*Window review fixes plan v2*); no number, export
  or command-line output changes:
  - nothing on the set-up step is cut off at the smallest size: rows stack, hints and titles wrap, and a
    "Choose file" button keeps its width; the advanced options sit in two columns and show words ("Gradient
    boosting (default)") instead of codes, with plain captions;
  - a `row_id` column in the data is chosen as the row-ID column when the file is read;
  - every "Your call" tick means *leave this column out*, and the side panel names the checks waiting for a
    call; the status line wraps instead of running under the button;
  - the checks report their progress and can be cancelled (`Audit.detect` takes optional `progress` and
    `cancel`, as `quantify` does; without them nothing changes);
  - the middle score reads "With the leaks fixed" in every mode; one plain sentence says what the scores
    describe, and the estimand, metric, intervals and no-skill score are under **Details**; a sentence above
    the bars says when two leaks mask or overlap each other; a share below zero is drawn to the left of a
    centre line, in grey;
  - tick boxes show keyboard focus and take Enter; Ctrl+Enter (Cmd+Enter) presses the main button, Escape
    cancels, Ctrl+1/2/3 open a step;
  - on Windows, text and the sizes that hold it follow the display scaling; `LEAKDEFLATOR_UI_SCALE` sets the
    scale by hand. In `report.html`, a negative share keeps a bar of its size.
- **Export the report** in the window now saves one zip file instead of writing eight or more loose files into
  a folder. Inside the zip, `report.html` is on top and everything else is in `files/`.
- Every export now has `report.html`, a plain-language report: the answer in a sentence, the score before and
  after the fixes, what to report, each leak explained for someone who has never heard of it, what each leak
  cost, the checks that found nothing, and a table of the other files saying when each is needed. Warnings
  that change how far the numbers can be trusted are shown near the top; settings and interval notes sit in a
  collapsed technical section. Until now an own-work audit exported no readable report at all.
- `Audit.export()` and `--out` write a zip when the path ends in `.zip`. In a zip without the input files,
  `reproduce.py` and `safe_pipeline.py` name the inputs by their absolute paths.
- The repository moved to https://github.com/leakdeflator/leakdeflator (10 December 2026); the old address
  redirects. To update a clone: `git remote set-url origin https://github.com/leakdeflator/leakdeflator.git`.
  The citation file, the package metadata (now with the issue tracker), the README and the user guide use the
  new address.
- CI also runs on macOS (Python 3.12, the window tests included), since macOS is named as supported; like the
  other jobs, it must pass before a merge. In CI a test that runs over 5 minutes now fails with a trace of where
  it stopped (`pytest-timeout`, new in the `dev` extra), and a job is stopped after 30 minutes. CI uses the
  Node.js 24 versions of the checkout and Python set-up steps (`actions/checkout@v6`, `actions/setup-python@v6`),
  since GitHub retires Node.js 20.
- The user guide explains how the near-copy and hidden-group checks decide, what can be set by hand, and when
  they fail.
- Everything that can be clicked in the desktop window is a button. "Advanced options", "Suggest it for me",
  "What each check said", "Show the summary as plain text" and "Start another audit" were underlined links.
  The three that fold something open stay filled while it is open.
- The desktop window has a new design. The three steps (set up, what we find, the answer) are down a side
  bar, with a tick on finished ones and a short note of what each holds.
  - Set up asks three plain questions (where the data is, how it was split, which column the model
    predicts), ticks each once it is answered, and repeats the answers in a panel on the right. A review of
    someone else's result, a predictions file or a script, and the advanced options (time, row ID and batch
    columns, date format, metric, model, bootstrap and seeds) are each one click away.
  - What we find shows one panel per leak found, with what was seen and how many test rows or features it
    concerns, in place of the table. The columns that wait for the user's word are ticked inside the panel of
    the leak that flagged them, under a question worded for that kind of leak. Script findings and input
    warnings have panels of their own. The checks that found nothing are named in one line, and what each
    said is one click away. A panel on the right says what measuring will do with the columns ticked so far.
  - The answer opens with the inflation in one sentence, then the leaky score, the corrected score and
    their difference with 95% intervals, then one bar per leak with its Shapley share, its interval and what
    the fix does alone and last. A review opens with whether the published score was reproduced. The
    stand-in check of ticked columns, the script's measured steps, the warnings and the preprocessing check
    each have a panel. Export, copy, the preprocessing check and the tick box for the input files are on the
    right, and "Start another audit" clears the window after asking.

  Every control of the old window is still there, and the audit, the summary text and the exported files are
  unchanged. The window draws its own rounded panels, buttons and bars; the boxes to type in use the Sun
  Valley theme through `sv-ttk`, which is new in the `gui` extra. Without `sv-ttk` the window still opens,
  with plainer boxes, and says in one line how to get the full look. The bars replace the matplotlib chart,
  so the window no longer imports matplotlib and no longer mentions it at start-up; matplotlib is still
  listed in the `gui` extra for now. The window opens at 1180x800 (minimum 980x680) and each step scrolls
  when it is taller than the window. The user guide, the README and the screenshots follow the new window.
  Tested on Python 3.12 with Tk 9 on Linux only.
- Near-copy check: the bar is 0.10 of the usual distance between training rows when the data has at least
  six numeric features, and stays at 0.05 with fewer. At 0.05 the check found 10% of the copies LeakBench
  plants in Abalone and 17% in Bike, because noise of 1% of each feature's spread is a larger share of the
  usual distance when there are few features. On the development seeds 0 to 9 the new bar finds 83% and 97%,
  the median recovery error on the near-copy scenario goes from 0.085 to 0.025 on Abalone and from 0.030 to
  0.000 on Bike, Parkinson's goes from 97.5% to all of them, the other six datasets were already complete,
  and no ordinary row is newly flagged in the clean or the near-copy runs. Six features is where simulated
  data with nothing planted stopped being flagged at 0.10 (0 to 1% of datasets with five features, up to
  38% with three). `Audit.detect(near_ratio=...)` and `NearDuplicateDetector(ratio=...)` still take a bar
  by hand; left out, the audit settles the bar once on the data as given, keeps it in `settings`, and
  `reproduce.py` passes it, so audits saved before this change are still repeated at 0.05. With one or two
  numeric features a finding now says that unrelated rows are often this close by chance. These are
  development results on stand-in copies of the UCI files; the judged run (below) confirms them.
- Target proxy check, numeric targets: a feature that scores at least 0.50 on its own is compared with the
  full model even when the full model is below the 0.80 gate, and is flagged for review when all the
  features together do no better than it does alone (`alone_min`; `None` switches it off). This finds a
  proxy behind a weak honest model. On the development seeds 0 to 9 the planted strong proxy is found in
  30 of 30 runs on Parkinson's (13 before) and 18 of 20 on Appliances (5 before); Abalone gains its two
  misses, Bike and diabetes are unchanged, Bike's natural proxies are still flagged, and no genuine column
  is flagged on any of the five regression datasets. Classification is untouched. These are development
  results; the judged run (below) confirms them.
- Script check: `LabelEncoder`, `OrdinalEncoder`, `OneHotEncoder` and the label binarizers fitted before
  the split are a possible leak (S1), no longer a found one. They learn only which categories exist.
- The README's benchmark section gives LeakBench's 10-dataset results and the tool comparison, and links to
  the user guide and the examples. The LeakageDetector setup notes explain the Windows install and how to tell
  a failed run from a clean result.
- Removed `paper/novelty_report.md`, an early working note.
- CI tests Python 3.10, 3.12 and 3.14 on Ubuntu and Windows (3.14 replaces 3.13, which is still tested
  locally before every push; same number of CI runs).
- `pyproject.toml` declares the licence as an SPDX expression (`license = "MIT"`, setuptools 77 or later)
  and drops the old licence classifier, so installing no longer prints setuptools' deprecation warnings.
- **Renamed: leakshap is now LeakDeflator** (name approved by Dr. Kadry on 2 December 2026). The package,
  the import and the commands are `leakdeflator` and `leakdeflator-gui` (`pip install leakdeflator`,
  `from leakdeflator import Audit`); `LeakshapError` is `LeakDeflatorError`; `report.json` has
  `leakdeflator_version`, and the files an export writes, the window title, the reviewer report and the
  documents say LeakDeflator. There is no alias for the old name. Every computed number is unchanged. The
  entries below keep the old name, as written at the time. The GitHub repository keeps its address until
  it moves to the shared organization. After updating, reinstall:
  `pip uninstall leakshap`, then `pip install -e ".[dev,gui]"`.
- Every result names its estimand (`AuditResult.estimand`, the summary, `report.json`, the GUI): `own_work`
  (a reference model retrained after every fix), `reviewer_filter` (any audit with a predictions file: those
  predictions scored on the test rows that survive the fixes) or `reviewer_surrogate` (a review without
  predictions: a stand-in model trained on the authors' split).
- The score computed from a predictions file is now called `reproduced` (`AuditResult.reproduced`,
  `scores.reproduced` in `report.json`, "Reproduced (predictions file)" in the GUI); `reported` is kept for
  the number a paper reports.
- With a predictions file, the target-proxy check now runs too. Its columns cannot be dropped from someone
  else's predictions, so they stay out of the Shapley game; in a review they can get a stand-in side check.
- When the fixes remove every test row (with a predictions file and a random split of repeated measures,
  every patient is on both sides), the audit says so in one warning, explains that a stand-in review can
  estimate the corrected score, and leaves out the random-removal comparison. The summary shows "n/a" for
  numbers that cannot be computed.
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
- On macOS without `sv-ttk`, the window stopped responding: Tk 8.6 kept itself busy with events forever when
  its pending theme work was still waiting as the window was built. The plain look now lets Tk finish that work
  before any widget exists, as the Sun Valley look already did (found by the macOS CI job; a step-by-step
  diagnosis on the runner found this the only quiet variant). Confirmed by the full macOS run on `main` after
  the merge (10 December 2026).
- On macOS the window could stop responding while it was hidden: a scrolling column asked whether its
  scroll bar was on screen to know whether it was packed, so it packed the bar again on every layout pass, and
  each pack started another pass. It now asks whether the bar is packed. Found by the new macOS CI job.
- When a file had both a target encoding built with the test rows and oversampling before the split, the
  rebuilt encoding was learned before the oversampling fix removed the synthetic training rows, so it averaged
  over synthetic rows too. The encoding is now rebuilt after the training rows are filtered. Audits without both
  leaks are unchanged.
- The safe training script stopped with "Sparse data was passed" when a text column had many categories;
  it now builds a dense table.
- Found by LeakBench's public datasets (each with a test):
  - On hourly data the hidden-ID check took calendar columns for an ID (weekday + month on Bike Sharing),
    reporting +0.17 inflation on clean data. Columns that the date, the hour, the weekday or the month of the
    time column decide (allowing 10% of rows to disagree) are no longer candidates. A calendar part is used
    only when most of its values hold more than one row, so one visit per day never hides a real ID.
  - When the fixes left no test rows (a time re-split followed by the group filter), retraining crashed with
    a scikit-learn error. The score is now missing and the existing "every test row removed" warning explains it.
  - The proxy check, the oversampling check and the group re-split guessed the task on their own. A
    whole-number regression target with few values (abalone rings) was treated as classes there, and the
    proxy check missed a planted proxy. Every check now uses the audit's task.
  - The proxy check crashed on a class with a single row.
- The random-removal comparison called a missing corrected score "beyond" random removal (with p = 1) and
  raised an empty-mean warning when the fixes left no test rows; it is now left out in that case.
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
- The tool comparison runs leakr 0.1.0 and BORG 0.3.1 too (WP10c, the supervisor's review A6): adapters in
  `benchmarks/compare/tools/`, an install script (`setup/leakr_borg.sh`), their rows added to the committed
  comparison with `run_compare.py --tools leakr,borg` (the other tools' rows unchanged byte for byte), and every
  case's data checked identical to the original run's (each row now records its case's SHA-256).
  `benchmarks/compare/PROTOCOL.md` describes how the cases are built, how each of the seven tools is run and what
  counts as found (A7). The paper's tables T1 and T2 have the two new columns.
- The evidence asked for by Dr. Kadry's review of the first report draft (WP10b), with every table built by
  `benchmarks/review_assets.py` into `results/review/review_tables.md`:
  - each LeakBench row records the effect of the duplicate filters beside removing as many random test rows,
    and the spread of the clean score across leak-free splits;
  - `benchmarks/run_lodo.py` chooses the near-copy bar and the proxy rule again with each dataset held out
    (it keeps the shipped values in every fold);
  - LeakBench can use another model for the audit and the truth; `detection_linear` repeats the judged runs
    with a linear model;
  - `examples/parkinsons/grouped_cv.py` checks the corrected score by grouped cross-validation over all
    patients, with RMSE in UPDRS points;
  - `benchmarks/runtime.py` times audits as leaks are added; `benchmarks/false_alarms.py` audits again the
    clean comparison cases that raised an alarm.
- `ROADMAP.md`: the shared task list of the project (what is done, what comes next in order, the working
  rules, the fixed decisions and the known limits), linked from the README.
- **Script checks** (`leakdeflator.script`): LeakDeflator reads the script or notebook that produced a
  result for the leaks that leave no trace in the data. The code is parsed with Python's `ast` module, never
  run, and there is no new dependency. 16 rules (S1 to S16): preprocessing, feature selection, resampling,
  statistics of all rows and target encoding before the split or outside cross-validation; transformers or
  samplers fitted on test rows; a model scored on its own training rows; no separate test set; test rows used
  to choose; splits that ignore groups or time; the target or an identifier among the features; rows copied
  before the split. Each finding gives the line (cell and line in a notebook), the reason and the fix, and is
  "found" or, where code alone cannot settle it, "possible".
- The script is an optional input of an audit: `Audit.from_files(..., script="train.py")`, `--script` on the
  command line, the field "Script or notebook" in the window. Each code finding is joined with the data
  findings (`Audit.script_findings`): both kinds of evidence when the data shows the same leak, "code only"
  otherwise. A possible group column becomes found when its values have rows on both sides of the split and
  is dropped when every row has its own value. The findings appear in the summary, `report.json`, the
  reviewer report (section "Script") and the model info sheet, which now answers L1.2 and L1.3 from the code
  and adds a question on test-set reuse. The script is copied and fingerprinted with the other inputs, and
  `reproduce.py` passes it on. Without a script, every output is as before.
- **Code leaks are measured, not only found.** When the script check finds a step fitted before the split
  (S1), feature selection before the split (S2) or a step fitted before cross-validation (S3), an audit that
  retrains its model runs a step of the same kind both ways on the corrected split and reports both scores
  and their difference with a 95% paired bootstrap interval (`Audit.measure_script_leaks`,
  `audit.script_effects`, `effect` in `report.json`, a line in the summary, a column in the reviewer report,
  the findings table of the window). The script is not run: the tool's imputation and scaling, `SelectKBest`
  or `PCA` stand in for the script's step, and a step with no stand-in is reported as not measured. With the
  default tree model the result says that scaling cannot show. `quantify(measure_script=False)` skips it.
  Script findings for S1 to S3 now carry the name of the step (`ScriptFinding.step`).
- LeakBench: `leakbench_summary.md` reports runs where every planted leak was found apart from runs with a
  miss (on the paper run: 738 runs at a median error of 0.002 and 93.5% coverage, 142 runs at 0.046 and
  34.5%), with one definition shared with the paper tables. Every run also records how many planted rows
  each row check found and what a planted proxy scores alone, with the other features and without it.
- LeakBench: a noise sweep of the planted near copies (`near_sweep`, `leakbench_near_sweep.csv`, a table in
  the summary). The same copies are planted at six noise levels from 0.5% to 10% of each feature's spread,
  and the planted rows found and ordinary rows flagged are counted at each. On the development seeds 0 to 9
  every copy is found at 0.5%; at the 1% the scenarios use, all but Abalone (83%) and Bike (97%); at 2%
  Abalone and Bike fall to 10% and 17%; at 5% between 0% and 79% depending on the dataset; at 10% none. The
  only ordinary row flagged is one Abalone row that the old bar flagged too.
- LeakBench: the configuration `detection`, the paper configuration on seeds 200 to 209 plus the noise
  sweep. The near-copy bar and the regression proxy rule were set on seeds 0 to 9; this is where they are
  judged.
- The judged LeakBench run of the detection improvements (`benchmarks/results/detection/`: seeds 200 to 209,
  which no rule was set on, all ten datasets, 1,040 audits, run on 8 December 2026 at commit `7be85b4`).
  Planted strong proxies in regression found on Parkinson's 30 of 30 and Appliances 18 of 20 (13 of 30 and 5 of
  20 in the paper run with the old rule), Abalone 30 of 30, Bike 20 of 20, diabetes 30 of 30; target proxies
  78% overall (70% in the paper run). Every planted near copy found; outside SMOTE scenarios, near copies
  flagged in 0.3% of runs, as in the paper run. At 1% noise, Abalone 81% and Bike 95% of planted copies found;
  at 2%, 6% and 17%. Runs where every planted leak was found: median error 0.002, interval coverage 97.2%;
  all runs with a planted leak: 89.4%. Oversampling 81% (86% in the paper run; the difference is HAR and
  digits, 2 runs and 1 run, and the oversampling check did not change).
- The judged LeakBench run of the three new checks (`benchmarks/results/new_leaks/`: seeds 100 to 109, the
  four built-in datasets, 560 audits). Every strong leak is found (ID leakage 80 of 80, and 40 of 40 through
  the proxy check when copies make the ID repeat; missingness 120 of 120; target encoding 120 of 120). Weak
  leaks: ID 38 of 40, missingness 33 of 40, target encoding 40 of 40. No control and no genuine column is
  flagged. Median recovery error 0.000, 0.000 and 0.005.
- `python -m leakdeflator.script train.py` checks a script on its own.
- 84 test scripts for the script checks (`benchmarks/compare/script_cases.py`): each leak as a leaky script,
  a clean twin and clean scripts written in unusual ways, all of them run by the tests.
- The script check next to six other script tools (`benchmarks/run_script_compare.py`; mlguard-lint,
  waldean, leaklens, demyst, reproguard, ml-code-smell-detector, installed by
  `benchmarks/compare/setup/script_tools.sh`), on the 84 test scripts, the paper's scripts and the 38 test
  files of Yang et al.'s tool. First run, rules frozen beforehand (`benchmarks/results/script_checks/`):
  every leak named on our own and the paper's scripts; on Yang et al.'s real notebooks 15 of 27
  preprocessing leaks and 3 of 4 overlap leaks, level with the best of the other tools (17 of 27) and not
  ahead. `first_run_notes.md` gives the cause of every miss.
- The script reader follows more habits of real notebooks: a column written through an attribute
  (`data.price = ...`), a function or lambda given to `apply`, both branches of an `if`, `scale()` and its
  relatives, `inplace=True`, loops and list comprehensions over a table, and the fold objects of
  scikit-learn before 0.18. Two new cases are leaks now: training rows that are split again when no other
  held-out part is scored (a table only named "train", the labelled part of a competition file), and folds
  drawn over the labels while the rows come from a table that learned something before the loop. 12 new
  test scripts (96 in all).
- A second outside set for the script comparison, fixed with its rules before the reader was changed: the
  100 notebooks Yang et al. labelled by hand (`--sample`, `second_set_rules.md`). Result
  (`second_run_notes.md`): the reader changes raise the 38 test files from 15 to 24 of 27 preprocessing
  leaks, but on the fresh notebooks the old and the new reader give the same counts (12 of 20 preprocessing,
  4 of 8 overlap, 5 of 32 multi-test leaks). Yang et al.'s own analysis names more on all three.
- A notebook is read around a cell that is not Python (another language, shell commands, half-written
  code); the summary, `report.json` (`script.skipped_cells`), the reviewer report and the command line say
  which cells were skipped. A `.py` file with a syntax error is refused as before.
- The script check sees more scoring: `model.evaluate()`, predictions compared with the true values by
  hand, and test rows given to `fit` as `validation_data` (S11: possible, and found when callbacks can
  stop or keep a model on that score). `keras.datasets.*.load_data()` gives training and test parts.
- Three more leak checks, each with its own finding, its own fix and its own share of the inflation:
  - **ID leakage** (`id_leakage`). A feature column that looks like a record number (nearly every value
    different, whole numbers or text) is scored alone. It is flagged when it predicts the target (AUC 0.60
    or R² 0.10, and better than 20 runs with the target shuffled): an identifier should carry no information
    about the outcome. The fix drops the columns the user confirms. The row-ID column named by the user is
    not a feature; if it predicts the target, the finding says so.
  - **Missingness proxy** (`missingness_proxy`). For every feature with at least 20 empty and 20 filled
    training cells, the empty/filled flag is scored alone. It is flagged at AUC 0.75 or R² 0.25; with more
    than two classes, each class is scored against the rest and the best one counts. The finding shows the
    share of empty cells per class. The fix drops the columns the user confirms.
  - **Target encoding before the split** (`target_encoding`). A numeric column whose values equal the
    average target of the rows sharing that value, over all rows but not over training rows, was computed
    with the test rows included. The rule: the all-rows averages reproduce at least 95% of the rows and at
    least five groups, and the training-rows averages reproduce fewer than half of those groups. A feature
    the target simply follows (last year's count, a risk score) matches with and without the test rows and
    is not flagged. The fix rebuilds the column from training rows (training means for test rows,
    out-of-fold values for training rows) when the category column is in the file, and drops the column
    otherwise. It needs no confirmation. An encoding built from training rows only is recognised and not
    flagged. Smoothed, leave-one-out and ordered encodings are not recognised.
- A column gets one explanation: an encoding, then an identifier, then emptiness, then a target proxy.
  `confirm_proxies` takes columns flagged by any of the three checks that ask first and sends each to its
  check; `Audit.flagged_columns()` and `Audit.confirmed_columns()` list them. The window shows the reason
  beside each tick box, `--drop-proxies` covers all three, the safe training script drops the confirmed
  columns and rebuilds a leaked encoding, and the model info sheet answers L1.2 (target encoding) and L2 (ID
  columns, empty cells). With a predictions file the three cannot join the Shapley game: ID and emptiness
  columns go to the stand-in check, and the reviewer report says an encoding leak cannot be measured there.
- The hidden-group check leaves target encodings out when it compares rows. Rows of one category share
  the encoded value, which it used to read as one entity measured several times. Files without an encoding
  are checked exactly as before.
- LeakBench plants the three leaks (weak and strong) and a harmless look-alike of each as a control, in
  their own scenario list and configurations (`--config new_leaks | new_leaks_dev | new_leaks_quick`).
  The paper configuration and the tool comparison are unchanged.
- **A user guide for people who do not program** (`docs/README.md`): installing, opening the window, preparing
  the files, auditing one's own work, reviewing someone else's, reading each number, the export, what each leak
  means and the tool's limits, with screenshots of the window. `docs/make_screenshots.py` retakes the
  screenshots on the Parkinson's example; `docs/images/architecture.svg` shows how an audit runs.
- **A second case study** (`examples/ml_for_beginners/`): a review of Microsoft's ML-For-Beginners cuisines
  lessons, which apply SMOTE before the split and report an accuracy of 0.80. It runs in reviewer mode with the
  author's predictions and checks the result against the known synthetic rows. The verdict and the "no
  inflation" estimate are right; the oversampling check cannot assess a table of 0/1 columns, so only the
  synthetic rows that are exact copies are found. `examples/README.md` indexes both cases.
- **Paper tables and figures from one command** (`python benchmarks/paper_assets.py`): the leakage taxonomy
  against seven tools (`benchmarks/compare/taxonomy.py`; leakr and BORG from their documentation until they
  are run), the tool comparison, LeakBench detection and recovery, and the detection, oversampling, recovery
  and architecture figures, built from the committed results into `benchmarks/results/paper/paper_assets/`.
- Tests that the user documents have no placeholder text and no broken links.
- A comparison with four other leakage tools (`benchmarks/run_compare.py`): Deepchecks, Yang et al.'s static
  analysis, LeakageDetector 2.0 and bioLeak. It covers LeakBench's planted data, 28 generated leaky and clean
  scripts, a capability matrix from each tool's documentation, and bioLeak's inflation estimates. There is an
  install script per tool, and `--bioleak-permutations fixed | refit`. The results are in
  `benchmarks/results/paper/comparison/`.
- LeakBench is now a package (`benchmarks/leakbench/`) with run configurations (`--config paper | quick`),
  parallel runs (`--jobs N`), resumable runs (`--resume`) and `environment.json` in every results folder
  (configuration, versions, Git commit, dataset checksums, times). Only `results/paper/` is committed.
- LeakBench uses six public UCI datasets besides the four built-in ones: Parkinson's Telemonitoring and HAR
  (split by patient or person), Bike Sharing and Appliances Energy (split by time, between two days), Wine
  Quality and Abalone. The files are read unchanged from `LEAKBENCH_DATA` and checked against their SHA-256.
  New planted leaks: near duplicates, hidden groups and temporal leakage.
- LeakBench's oracle: every scenario is compared with its clean twin (same rows and leak-free split, nothing
  planted), giving the true inflation, the recovery error and how often the interval covers the truth (pooled
  over seed repeats and for one split). An interaction experiment keeps the natural leak of Parkinson's and
  Bike and plants a second one, to compare the true interaction with the estimate. `checks.py` checks every
  clean base without LeakDeflator; `benchmarks/clean_bases.md` records how each base is made leak-free.
- CI runs the quick LeakBench configuration in a separate job.
- Reviewer mode, to check someone else's reported result from their files:
  - `Audit.review(data, split, target, reported, reported_metric, predictions=None, ...)`, `--reported` and
    `--reported-metric` on the command line, and "Review someone else's files" in the GUI. The reported score
    is read as written (`0.97`, `97%`); its rounding range is kept, and a score outside the metric's range
    is an input error. The review is scored with the reported metric (`auc` is read as `roc_auc`).
  - With the authors' predictions, a reproduction check compares the reported number's rounding range with
    the reproduced score's 95% interval: "consistent" or "could not be reproduced", which then comes first
    in the summary, the report and the GUI. When no combination of fixes can be scored, the reproduced
    score is bootstrapped on its own for this check.
  - `Audit.proxy_side_check()`: in a review with predictions, the confirmed target proxies are checked with
    a stand-in model trained with and without them (paired bootstrap interval), labelled as such and kept
    outside the Shapley shares. `--drop-proxies` and the GUI's proxy boxes run it.
  - `reviewer_report.md` and `reviewer_report.html` (one self-contained page): reproduction check, inputs
    with SHA-256 fingerprints, scores with their estimand, findings, leak shares, the proxy side check,
    limitations and how to reproduce. Every interval names its method.
  - Reviews copy their input files into the export by default, and each copy is checked against the SHA-256
    recorded when the file was loaded (`export(copy_inputs=...)`, `--copy-inputs`/`--no-copy-inputs`, a
    GUI check box). `reproduce.py` re-creates the review with `Audit.review` and repeats the side check.
- Every export also writes `cleaned_data.csv` (the data without the rows the fixes take out, `row_id`
  first) and `removed_rows.csv` (`row_id`, `split_before`, `reason`, `detail`); `Audit.removed_rows()`
  returns the same table. Each row is listed once, under the first fix that removed it, with details such
  as "copy of training row r87", the parents of a synthetic row, the shared group or the time value.
- The SHA-256 of every input file is recorded in `report.json` (`inputs.sha256`).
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
