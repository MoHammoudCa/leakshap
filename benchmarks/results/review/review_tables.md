# Tables for Dr. Kadry's review of Report Draft 1

Written by `benchmarks/review_assets.py` from the committed results; not edited by hand.

## Removing flagged rows against removing random rows (review A1)

For every audit where a row filter removed test rows: the inflation it removed, and the band (2.5% to 97.5%) of what removing as many random unflagged test rows does to the same predictions.

| Filter | Audits | Median effect | Median of the random band's upper end | Effect beyond the band |
| --- | --- | --- | --- | --- |
| Exact duplicates | 389 | +0.019 | +0.006 | 83% |
| Near copies | 160 | +0.011 | +0.003 | 80% |

Re-splits (330 audits with a group or hidden-group leak): the clean score varies from one leak-free split to the next with a median standard deviation of 0.030, against a median estimated inflation of +0.053; the truth averages 10 such splits.

## Thresholds chosen by leaving one dataset out (review A2)

With each of the 10 datasets held out in turn, the rule fixed before the run chose the shipped near-copy bar in 10 of 10 folds and the shipped proxy rule (alone_min 0.5) in 5 of 5 folds with a numeric target. On all ten datasets together it chooses 0.1 and 0.5, the shipped values. Details: `results/lodo/lodo_summary.md`.

## A second model family (review A3)

| Reference model | Runs with a planted leak | Median error, every leak found | Coverage, every leak found | Coverage, all runs |
| --- | --- | --- | --- | --- |
| Gradient boosting (shipped) | 880 | 0.002 | 97.2% | 89.4% |
| Linear (Ridge, logistic regression) | 880 | 0.002 | 99.5% | 91.7% |

True inflation of the same 880 scenarios under the two families: Spearman correlation 0.65, median absolute difference 0.047. Inflation depends on the model, so each family is judged against its own truth.

## Run time by number of leaks (review A5)

Synthetic dataset, the tool's defaults (2,000 bootstrap samples, 5 seed repeats), median of three audits, one process on a two-core machine.

| Leaks planted | Players (leaks found) | Combinations scored | Model fits per split | Seconds |
| --- | --- | --- | --- | --- |
| 1 | 1 | 2 | 1 | 1 |
| 2 | 2 | 4 | 1 | 1 |
| 3 | 3 | 8 | 2 | 12 |
| 4 | 4 | 16 | 4 | 17 |
| 5 | 4 | 16 | 4 | 31 |
| 6 | 4 | 16 | 4 | 30 |
| 7 | 5 | 32 | 8 | 61 |
| 8 | 6 | 64 | 16 | 169 |

## False alarms on clean cases (review B12)

6 clean cases raised an alarm. Inflation as audited: largest 0.019; if the user dropped every flagged column: largest 0.019. Details: `results/paper/comparison/false_alarms.md`.

## Parkinson's example by grouped cross-validation (review A4, B14)

Dr. Kadry's review (A4, B14). R² and RMSE in UPDRS points, 95% intervals. Written by `grouped_cv.py`.

| Evaluation | R² | RMSE (UPDRS points) |
| --- | --- | --- |
| As reported: random split, all features | 0.996 (0.993 to 0.997) | 0.540 (0.467 to 0.609) |
| LeakDeflator's corrected estimate (one patient-wise split plus five more) | -0.786 (-6.804 to 0.527) | 10.536 (4.942 to 14.004) |
| Grouped 5-fold cross-validation over all 42 patients, total_UPDRS dropped | -0.498 (-1.159 to -0.058) | 9.948 (8.212 to 11.659) |

Intervals: LeakDeflator's own (pooled over its splits); for cross-validation, a bootstrap of the 42 patients (2,000 samples) on the out-of-fold predictions.
