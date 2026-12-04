# LeakBench

LeakBench plants leaks of known strength in clean public datasets, audits them with LeakDeflator, and checks the answers against the known truth.

```bash
python benchmarks/run_leakbench.py                  # the paper configuration, about 10 minutes -> results/paper/
python benchmarks/run_leakbench.py --config quick   # synthetic data, 2 seeds, under a minute -> results/quick/
python benchmarks/run_leakbench.py --jobs 4         # 4 scenarios at a time (each worker uses one thread)
python benchmarks/run_leakbench.py --resume         # continue a run that was interrupted
```

Each finished scenario is saved at once (`runs.partial.jsonl` in the output folder), so `--resume` only runs
what is missing. Tables are always written in the configuration's order: a resumed or parallel run gives the
same numbers as an uninterrupted one. Every results folder also gets `environment.json`, which records
what produced it: the configuration, the Python and library versions, the operating system, the Git commit
(and whether there were uncommitted changes), a SHA-256 fingerprint of every dataset as loaded, and the
start and end times.

The code is the package `benchmarks/leakbench/`: `datasets.py` (loaders), `plant.py` (planting leaks),
`configs.py` (scenarios and run configurations), `run.py` (one audit), `engine.py` (a whole configuration),
`report.py` (the summary), `environment.py` (what produced a run) and `cli.py`. Only `results/paper/` is committed; every other results folder,
such as `results/quick/`, is ignored by Git, so a quick run can never overwrite the paper's results.

## Datasets

All four come with scikit-learn, so nothing needs to be downloaded:

| Dataset | Task | Notes |
| --- | --- | --- |
| breast_cancer | binary | AUC close to 1, so leaks have little room to inflate it |
| digits | binary (digit >= 5) | integer pixels, used to test hidden-group false alarms |
| diabetes | regression (R²) | the hardest task, where leaks inflate the score most |
| synthetic | binary, 85/15 | imbalanced, used for oversampling |

Each run uses 500 base rows and a random 75/25 split.

## Planted leaks

| Leak | Low | High |
| --- | --- | --- |
| Exact duplicates: training rows copied into the test set | 10% of the test set | 40% of the test set |
| Group overlap: every row repeated with 5% jitter, as repeated measurements of one entity | 3 repeats | 8 repeats |
| Target proxy: the target plus noise | noise 1.5 × sd(y) | noise 0.4 × sd(y) |
| SMOTE before the split | half the class gap filled | the whole gap filled |

## Measurements

- **Detection and false alarms.** Each detector is checked on runs where its leak was planted and on runs where it was not.
- **Ranking.** When one leak is planted strong and another weak, the strong one should get the larger Shapley value.
- **Interactions.** The pairwise interaction index for every pair of fixes.
- **Order dependence.** For every order of applying the fixes one at a time, each leak's credit is recorded. The largest change, as a share of the total inflation, shows how much a one-at-a-time report depends on the order chosen.
- **Proxy sensitivity.** How often a planted proxy is found as its noise grows.

The results are in `results/paper/leakbench_summary.md`, with every run in `results/paper/leakbench_runs.csv` and the proxy sweep in `results/paper/leakbench_proxy_sweep.csv`.

## Notes

- The benchmark confirms only the planted proxy column. Other flagged features are counted as review flags. In the real workflow the user reviews every flag before anything is dropped.
- Inflation on breast_cancer and digits is small because their AUC is already close to 1.

## Tests

Two test files guard the benchmark and what it found:

- `tests/test_leakbench.py` runs one planted-duplicate scenario and one clean scenario from LeakBench. The duplicate must be found and measured, the Shapley values must add up to the inflation, and the clean run must have no false alarms. It also checks that the same scenario and seed always give the same numbers, that resumed and parallel runs give the same table as a normal one, and that no configuration but `paper` writes to `results/paper/`.
- `tests/test_benchmark_fixes.py` covers the three detector problems the first benchmark run exposed:
  1. Exact duplicates were taken for a hidden ID. The hidden-group search now counts each distinct row once.
  2. Image pixels were taken for a hidden ID. A key must now be nominal: equal values must matter at least 4 times more than nearby values.
  3. A proxy was missed when group leakage was also present. The proxy check now uses grouped cross-validation when a group column is given.

The full benchmark is not part of the test suite because it takes about 10 minutes.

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
