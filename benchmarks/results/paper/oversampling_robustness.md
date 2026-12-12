# Oversampling detector robustness

Seeds: [0, 1, 2]. LeakDeflator 0.1.0.dev0, scikit-learn 1.9.1, imbalanced-learn 0.14.2, numpy 2.5.5, pandas 3.1.2, Python 3.13.14, Linux.

## Acceptance (implementation plan, WP1 step 1.10)

| Check | Target | Result | Pass |
| --- | --- | --- | --- |
| SMOTE, Borderline, ADASYN, SMOTE-NC, SMOTE-ENN, SMOTE-Tomek, full precision | recall >= 0.95, precision >= 0.99 (worst run) | worst recall 0.956 (SMOTE-ENN), worst precision 1.000 | yes |
| Rounded data | detected down to at least 3 decimals | detected in 12: 100%, 10: 100%, 8: 100%, 6: 100%, 5: 100%, 4: 100%, 3: 100% | yes |
| Clean datasets + LeakBench scenarios without SMOTE | no class flagged | 0 of 24 clean runs and 0 of 81 LeakBench runs flagged | yes |
| 20,000 rows (33,850 after SMOTE) | under 10 s | 5.6 s | yes |
| Fix | within 0.01 of the oracle (AUC) | largest gap 0.009 over 5 seeds | yes |

## All cases

Recall: share of true synthetic rows found. Precision: share of flagged rows that are synthetic.
Means over seeds. Clean data: recall is empty; 'detected' and 'flagged' must be 0.

| Group | Case | Runs | Detected | Recall | Precision | Rows flagged | Max seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| variant | SMOTE | 3 | 100% | 0.992 | 1.000 | 411 | 0.1 |
| variant | Borderline-SMOTE | 3 | 100% | 0.991 | 1.000 | 411 | 0.1 |
| variant | ADASYN | 3 | 100% | 0.993 | 1.000 | 413 | 0.1 |
| variant | SMOTE-NC | 3 | 100% | 0.990 | 1.000 | 411 | 0.1 |
| variant | SVM-SMOTE | 3 | 100% | 0.776 | 0.936 | 344 | 0.1 |
| variant | SMOTE-ENN | 3 | 100% | 0.965 | 1.000 | 389 | 0.1 |
| variant | SMOTE-Tomek | 3 | 100% | 0.992 | 1.000 | 411 | 0.1 |
| rounding | 12 decimals | 3 | 100% | 0.992 | 1.000 | 411 | 0.1 |
| rounding | 10 decimals | 3 | 100% | 0.992 | 1.000 | 411 | 0.1 |
| rounding | 8 decimals | 3 | 100% | 0.991 | 1.000 | 411 | 0.1 |
| rounding | 6 decimals | 3 | 100% | 0.988 | 1.000 | 410 | 0.1 |
| rounding | 5 decimals | 3 | 100% | 0.989 | 1.000 | 410 | 0.1 |
| rounding | 4 decimals | 3 | 100% | 0.991 | 1.000 | 411 | 0.1 |
| rounding | 3 decimals | 3 | 100% | 0.988 | 1.000 | 410 | 0.1 |
| rounding | 2 decimals | 3 | 100% | 0.981 | 0.998 | 407 | 0.1 |
| rounding | 1 decimals | 3 | 100% | 0.812 | 0.958 | 351 | 0.1 |
| transform after SMOTE | standard | 3 | 100% | 0.992 | 1.000 | 411 | 0.1 |
| transform after SMOTE | min-max | 3 | 100% | 0.992 | 1.000 | 411 | 0.1 |
| transform after SMOTE | log | 3 | 0% | 0.000 |  | 0 | 0.0 |
| numeric columns | 2 | 3 | 100% | 0.986 | 1.000 | 408 | 0.0 |
| numeric columns | 3 | 3 | 100% | 0.990 | 1.000 | 411 | 0.1 |
| numeric columns | 5 | 3 | 100% | 0.986 | 1.000 | 409 | 0.1 |
| numeric columns | 20 | 3 | 100% | 0.987 | 1.000 | 411 | 0.1 |
| numeric columns | 50 | 3 | 100% | 0.987 | 1.000 | 412 | 0.2 |
| imbalance | 1:2 | 3 | 100% | 0.980 | 1.000 | 496 | 0.3 |
| imbalance | 1:6 | 3 | 100% | 0.989 | 1.000 | 1030 | 0.2 |
| imbalance | 1:19 | 3 | 100% | 0.996 | 1.000 | 1333 | 0.2 |
| imbalance | 1:49 | 3 | 100% | 0.999 | 1.000 | 1427 | 0.2 |
| partial fill | 15% -> 17% | 3 | 0% | 0.000 |  | 0 | 0.0 |
| partial fill | 15% -> 23% | 3 | 100% | 0.982 | 1.000 | 58 | 0.0 |
| partial fill | 15% -> 33% | 3 | 100% | 0.988 | 1.000 | 159 | 0.1 |
| extrapolation option | SVM-SMOTE, option on | 3 | 100% | 0.748 | 0.823 | 377 | 0.0 |
| extrapolation option | SVM-SMOTE, option on, wider search | 3 | 100% | 0.978 | 0.853 | 476 | 0.3 |
| extrapolation option | SVM-SMOTE, option off, wider search | 3 | 100% | 0.791 | 0.937 | 350 | 0.3 |
| clean data | iris | 3 | 0% |  |  | 0 | 0.0 |
| clean data, extrapolation on | iris | 3 | 0% |  |  | 0 | 0.0 |
| clean data | wine | 3 | 0% |  |  | 0 | 0.0 |
| clean data, extrapolation on | wine | 3 | 0% |  |  | 0 | 0.0 |
| clean data | breast_cancer | 3 | 0% |  |  | 0 | 0.0 |
| clean data, extrapolation on | breast_cancer | 3 | 0% |  |  | 0 | 0.0 |
| clean data | digits | 3 | 0% |  |  | 0 | 0.3 |
| clean data, extrapolation on | digits | 3 | 0% |  |  | 0 | 0.7 |
| clean data | integer grid | 3 | 0% |  |  | 0 | 0.2 |
| clean data, extrapolation on | integer grid | 3 | 0% |  |  | 0 | 0.6 |
| clean data | lag features | 3 | 0% |  |  | 0 | 0.1 |
| clean data, extrapolation on | lag features | 3 | 0% |  |  | 0 | 0.1 |
| clean data | imbalanced, no oversampling | 3 | 0% |  |  | 0 | 0.1 |
| clean data, extrapolation on | imbalanced, no oversampling | 3 | 0% |  |  | 0 | 0.1 |
| clean data | exact derived columns | 3 | 0% |  |  | 0 | 0.1 |
| clean data, extrapolation on | exact derived columns | 3 | 0% |  |  | 0 | 0.1 |
| size | 20,000 rows | 1 | 100% | 0.986 | 1.000 | 13657 | 5.6 |

## LeakBench scenarios

Each LeakBench scenario (duplicates, groups, proxies, SMOTE, combinations) on its datasets, with the group column declared as LeakBench's audits do. LeakBench balances the classes, so a sample that is almost balanced already (digits) gets few or no SMOTE rows.

| Dataset | SMOTE rows planted | Runs | Mean rows planted | Detected |
| --- | --- | --- | --- | --- |
| breast_cancer | 10 or more | 6 | 629 | 100% |
| breast_cancer | none | 27 | 0 | 0% |
| digits | 10 or more | 4 | 88 | 100% |
| digits | fewer than 10 | 2 | 0 | 0% |
| digits | none | 27 | 0 | 0% |
| synthetic | 10 or more | 6 | 1643 | 100% |
| synthetic | none | 27 | 0 | 0% |

## Fix versus oracle (AUC)

Oracle: the true synthetic rows removed, then the same re-oversampling of the training rows.

| Seed | Leaky | Fixed | Oracle | Fixed - oracle |
| --- | --- | --- | --- | --- |
| 0 | 0.990 | 0.962 | 0.953 | +0.009 |
| 1 | 0.993 | 0.988 | 0.990 | -0.002 |
| 2 | 0.991 | 0.929 | 0.937 | -0.008 |
| 3 | 0.999 | 0.989 | 0.990 | -0.001 |
| 4 | 0.999 | 0.993 | 0.989 | +0.004 |

## Notes

- Partial fills that add fewer than 10 synthetic rows are below the detector's floor (min_hits = 10) by design.
- SVM-SMOTE also places rows beyond a real row. That real row then lies between its own synthetic row and its neighbour, so some real rows are flagged (lower precision). The extrapolation option with a wider search finds the extrapolated rows but flags more real parents, so it stays off by default.
- A non-linear transform after SMOTE (log) bends the lines SMOTE draws, so the rows no longer lie on a segment; the detector reports no oversampling. Linear rescaling (standard, min-max) keeps lines straight and is detected.
- A numeric column given new values after oversampling (such as a fresh ID for each new row) does not lie on the line, which hides the synthetic rows. Declare such columns as group or ID columns so they are not used as features (LeakBench's 'entity' column is declared this way).
