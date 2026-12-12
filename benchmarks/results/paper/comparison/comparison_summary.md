# Tool comparison

| Tool | Version | Cases run |
| --- | --- | --- |
| LeakDeflator | this commit | 322 of 322 |
| Deepchecks | 0.19.1 | 322 of 322 |
| Yang et al. | commit a7d038b | 28 of 28 |
| LeakageDetector | program main | 28 of 28 |
| bioLeak | 0.4.1 | 322 of 322 |
| leakr | 0.1.0 | 322 of 322 |
| BORG | 0.3.1 | 322 of 322 |

bioLeak permutation test: labels shuffled without refitting (perm_refit = FALSE). Every tool runs with its default settings otherwise.

## Capability matrix

Documented capability, then the observed share of planted cases where the tool reported that kind of leak (cases run).

| Leak | LeakDeflator | Deepchecks | Yang et al. | LeakageDetector | bioLeak | leakr | BORG |
|---|---|---|---|---|---|---|---|
| Same or near-identical rows in train and test | sees; observed 100% (147) | partly (exact copies); observed 49% (147) | cannot (reads code) | cannot (reads code) | sees; observed 100% (147) | sees (train/test contamination; exact and near duplicates); observed 29% (147) | sees (index overlap, duplicate rows); observed 45% (147) |
| Oversampling before the split | sees (in the data); observed 97% (32) | cannot; observed 0% (32) | sees (in the code); observed 100% (2) | sees (in the code); observed 100% (2) | partly (as near duplicates); observed 97% (32) | not documented; observed 0% (32) | not documented; observed 0% (32) |
| Entity on both sides (group column known) | sees; observed 100% (87) | cannot; observed 0% (87) | cannot | cannot | prevents with grouped splits; audit sees near duplicates; observed 93% (87) | partly (shared IDs between training and test); observed 0% (87) | sees, given a group column; observed 100% (87) |
| Entity on both sides (no group column) | sees (hidden-group search); observed 50% (12) | cannot; observed 0% (12) | cannot | cannot | cannot (needs the group column); observed 50% (12) | cannot; observed 0% (12) | cannot (needs the group column); observed 0% (12) |
| Test rows older than training rows | sees (with a time column); observed 100% (19) | sees (with a date column); observed 100% (19) | cannot; observed 0% (1) | cannot; observed 0% (1) | prevents with time-ordered splits; observed 0% (19) | sees (temporal detector, with a time column); observed 100% (19) | sees (with a time column); observed 100% (19) |
| A feature that stands in for the target | sees; observed 81% (108) | sees; observed 63% (108) | cannot | cannot | sees (target leakage scan); observed 81% (108) | sees (target leakage); observed 0% (108) | sees (correlation with the target); observed 0% (108) |
| Preprocessing or feature selection fitted on test data | sees in the script, when it is given (script check); observed 100% (6) | cannot; observed 0% (6) | sees; observed 100% (6) | sees; observed 100% (6) | prevents (fits preprocessing inside folds); does not check user code; observed 0% (6) | not documented; observed 0% (6) | sees in fitted preprocessing objects (scaler, PCA, recipe); not in user code; observed 0% (6) |
| Test data reused to choose a model | sees in the script, when it is given (script check); observed 100% (3) | cannot; observed 0% (3) | sees; observed 100% (3) | sees; observed 100% (3) | prevents with nested resampling; observed 0% (3) | not documented; observed 0% (3) | not documented; observed 0% (3) |
| Estimates how much a leak inflates the score | yes: builds the corrected evaluation itself, one split or a predictions file, with an interval | no | no | no | yes: Delta LSI between a naive and a guarded pipeline the user builds | no | partly: compares random with blocked cross-validation it builds itself, not a given split |
| Splits the inflation between several leaks | yes (Shapley values with intervals) | no | no | no | no | no | no |
| What the user provides | data files and the split (or a predictions file), and the script if there is one, in a GUI or command line | two DataFrames, in Python code | a Python script, on the command line | a Jupyter notebook, in VS Code | data, metadata and two pipelines, in R code | a data frame and the split, in R code | a data frame, the split and column names, in R code |

Sources: LeakDeflator: LeakDeflator documentation (README, docs/) in this repository; Deepchecks: Deepchecks documentation, tabular checks gallery, version 0.19 (docs.deepchecks.com/0.19); Yang et al.: Yang et al., Data Leakage in Notebooks: Static Detection and Better Processes, ASE 2022 (arXiv:2209.03345), and README of github.com/malusamayo/leakage-analysis at a7d038b; LeakageDetector: Truong et al., LeakageDetector 2.0, ICSME 2025 (arXiv:2509.15971), and README of github.com/SE4AIResearch/DataLeakage_JupyterNotebook_Fall2024 at b296a02; bioLeak: bioLeak README and vignette 'bioLeak-intro' (sections make_split_plan, audit_leakage, delta_lsi), github.com/selcukorkmaz/bioLeak at 55a2193 (version 0.4.1); leakr: leakr 0.1.0 reference manual and README on CRAN (published 26 October 2025), github.com/cherylisabella/leakr at tag v0.1.0; BORG: BORG 0.3.1 reference manual and README on CRAN (29 March 2026), github.com/gcol33/BORG at tag v0.3.1.

## Planted data (LeakBench scenarios)

Share of cases where the tool reported the planted leak's kind (and any alarm at all).

| Planted | LeakDeflator | Deepchecks | bioLeak | leakr | BORG |
|---|---|---|---|---|---|
| dup | 100% (117), any alarm 100% (117) | 62% (117), any alarm 100% (117) | 100% (117), any alarm 100% (117) | 37% (117), any alarm 42% (117) | 56% (117), any alarm 95% (117) |
| near | 100% (30), any alarm 100% (30) | 0% (30), any alarm 57% (30) | 100% (30), any alarm 100% (30) | 0% (30), any alarm 0% (30) | 0% (30), any alarm 0% (30) |
| group | 100% (87), any alarm 100% (87) | 0% (87), any alarm 94% (87) | 93% (87), any alarm 97% (87) | 0% (87), any alarm 0% (87) | 100% (87), any alarm 100% (87) |
| hidden | 50% (12), any alarm 75% (12) | 0% (12), any alarm 50% (12) | 50% (12), any alarm 75% (12) | 0% (12), any alarm 0% (12) | 0% (12), any alarm 0% (12) |
| temporal | 100% (18), any alarm 100% (18) | 100% (18), any alarm 100% (18) | 0% (18), any alarm 100% (18) | 100% (18), any alarm 100% (18) | 100% (18), any alarm 100% (18) |
| proxy | 81% (108), any alarm 100% (108) | 63% (108), any alarm 87% (108) | 81% (108), any alarm 100% (108) | 0% (108), any alarm 31% (108) | 0% (108), any alarm 67% (108) |
| proxy_strict | 79% (108), any alarm 100% (108) | 42% (108), any alarm 87% (108) | 8% (108), any alarm 100% (108) | 0% (108), any alarm 31% (108) | 0% (108), any alarm 67% (108) |
| smote | 97% (30), any alarm 97% (30) | 0% (30), any alarm 100% (30) | 97% (30), any alarm 97% (30) | 0% (30), any alarm 0% (30) | 0% (30), any alarm 50% (30) |
| **nothing planted: false alarms** | 20% (30) | 60% (30) | 60% (30) | 0% (30) | 0% (30) |

False alarms on the clean data, by what was reported:

- LeakDeflator: proxy (5), overlap (1)
- Deepchecks: other (9), proxy (5), other+proxy (4)
- bioLeak: overlap (15), overlap+proxy (3)
- leakr: none
- BORG: none

## Generated scripts (code-level leaks)

Leaky scripts: share where the tool reported the leak's kind. Clean twins: any alarm.

| Scenario | LeakDeflator | Deepchecks | Yang et al. | LeakageDetector | bioLeak | leakr | BORG |
|---|---|---|---|---|---|---|---|
| oversampling_code | 100% (2); clean twin alarm 50% (2) | 0% (2); clean twin alarm 100% (2) | 100% (2); clean twin alarm 0% (2) | 100% (2); clean twin alarm 0% (2) | 100% (2); clean twin alarm 100% (2) | 0% (2); clean twin alarm 0% (2) | 0% (2); clean twin alarm 0% (2) |
| preprocessing_code | 100% (3); clean twin alarm 67% (3) | 0% (3); clean twin alarm 67% (3) | 100% (3); clean twin alarm 0% (3) | 100% (3); clean twin alarm 0% (3) | 0% (3); clean twin alarm 33% (3) | 0% (3); clean twin alarm 0% (3) | 0% (3); clean twin alarm 0% (3) |
| selection_code | 100% (3); clean twin alarm 67% (3) | 0% (3); clean twin alarm 67% (3) | 100% (3); clean twin alarm 0% (3) | 100% (3); clean twin alarm 0% (3) | 0% (3); clean twin alarm 100% (3) | 0% (3); clean twin alarm 0% (3) | 0% (3); clean twin alarm 0% (3) |
| multi_test_code | 100% (3); clean twin alarm 67% (3) | 0% (3); clean twin alarm 33% (3) | 100% (3); clean twin alarm 0% (3) | 100% (3); clean twin alarm 0% (3) | 0% (3); clean twin alarm 33% (3) | 0% (3); clean twin alarm 0% (3) | 0% (3); clean twin alarm 0% (3) |
| split_groups_code | 100% (1); clean twin alarm 0% (1) | 0% (1); clean twin alarm 100% (1) | 0% (1); clean twin alarm 0% (1) | 0% (1); clean twin alarm 0% (1) | 100% (1); clean twin alarm 100% (1) | 0% (1); clean twin alarm 0% (1) | 100% (1); clean twin alarm 0% (1) |
| split_time_code | 100% (1); clean twin alarm 0% (1) | 100% (1); clean twin alarm 100% (1) | 0% (1); clean twin alarm 0% (1) | 0% (1); clean twin alarm 0% (1) | 0% (1); clean twin alarm 100% (1) | 100% (1); clean twin alarm 0% (1) | 100% (1); clean twin alarm 0% (1) |
| duplicates_code | 100% (1); clean twin alarm 100% (1) | 100% (1); clean twin alarm 100% (1) | 0% (1); clean twin alarm 0% (1) | 0% (1); clean twin alarm 0% (1) | 100% (1); clean twin alarm 0% (1) | 100% (1); clean twin alarm 0% (1) | 100% (1); clean twin alarm 0% (1) |

## bioLeak's inflation estimate (Delta LSI) on split leaks

bioLeak compares a naive pipeline with a guarded one that the user builds from a known group or time column. Where no column is known (hidden groups), it cannot build the guarded pipeline.

| Planted | Cases | Estimate given | Valid interval | Median Delta LSI (bioLeak's metric) |
| --- | --- | --- | --- | --- |
| dup+group | 24 | 24 | 0 | 0.017 |
| dup+group+smote | 15 | 15 | 0 | 0.001 |
| dup+temporal | 6 | 6 | 0 | 4.043 |
| group | 24 | 24 | 0 | 0.033 |
| group+proxy | 24 | 24 | 0 | 0.000 |
| hidden | 6 | 0 | 0 | nan |
| hidden+proxy | 6 | 0 | 0 | nan |
| proxy+temporal | 6 | 6 | 0 | 0.963 |
| temporal | 6 | 6 | 0 | 9.932 |

Run time 61.0 minutes with 2 jobs.