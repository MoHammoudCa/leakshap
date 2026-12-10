# Parkinson's example: the corrected score by grouped cross-validation

Dr. Kadry's review (A4, B14). R² and RMSE in UPDRS points, 95% intervals. Written by `grouped_cv.py`.

| Evaluation | R² | RMSE (UPDRS points) |
| --- | --- | --- |
| As reported: random split, all features | 0.996 (0.993 to 0.997) | 0.540 (0.467 to 0.609) |
| LeakDeflator's corrected estimate (one patient-wise split plus five more) | -0.786 (-6.804 to 0.527) | 10.536 (4.942 to 14.004) |
| Grouped 5-fold cross-validation over all 42 patients, total_UPDRS dropped | -0.498 (-1.159 to -0.058) | 9.948 (8.212 to 11.659) |

Intervals: LeakDeflator's own (pooled over its splits); for cross-validation, a bootstrap of the 42 patients (2,000 samples) on the out-of-fold predictions.
