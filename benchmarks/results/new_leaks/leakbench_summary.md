# LeakBench summary

560 audits over 4 datasets.

## Detection

| Leak | Detected when planted | Flagged when not planted |
| --- | --- | --- |
| exact_duplicates | 100% (40 runs) | 0% (520 runs) |
| group_leakage | 100% (40 runs) | 0% (520 runs) |
| target_proxy | 100% (40 runs) | 0% (520 runs) |

Genuine features also flagged as possible proxies (left for the user to review, never dropped): breast_cancer 5.3, diabetes 0.1, digits 0.1, synthetic 0.1 per audit on average.

## ID, missingness and target-encoding leaks

Detected: the planted column is flagged by its own check. Caught elsewhere: another column check flagged it, so it could still be dropped. Other columns: genuine columns the check flagged, per audit.

| Leak | Detected, strong | Detected, weak | Caught elsewhere | Other columns flagged |
| --- | --- | --- | --- | --- |
| id_leakage | 67% (120 runs) | 95% (40 runs) | 25% | 0.00 |
| missingness_proxy | 100% (120 runs) | 82% (40 runs) | 0% | 0.00 |
| target_encoding | 100% (120 runs) | 100% (40 runs) | 0% | 0.00 |

## Controls

Harmless look-alikes that must not be flagged. Score change: the control's score minus its clean twin's (median), which shows what the look-alike column itself does to the model.

| Check | Control flagged | Control | Score change |
| --- | --- | --- | --- |
| id_leakage | 0% (40 runs) | record numbers in random order | +0.001 |
| missingness_proxy | 0% (40 runs) | cells emptied at random | -0.000 |
| target_encoding | 0% (40 runs) | an encoding computed from training rows only | -0.111 |

## Detection as the new leaks get weaker

id_leakage, by noise in the record order:

| Dataset | 0.05 | 0.2 | 0.5 | 1.0 | 2.0 |
| --- | --- | --- | --- | --- | --- |
| breast_cancer | 100% | 100% | 100% | 40% | 0% |
| diabetes | 100% | 100% | 80% | 0% | 0% |
| digits | 100% | 100% | 100% | 10% | 0% |
| synthetic | 100% | 100% | 100% | 40% | 10% |

missingness_proxy, by gap between the shares of empty cells:

| Dataset | 0.9 | 0.7 | 0.5 | 0.3 | 0.1 |
| --- | --- | --- | --- | --- | --- |
| breast_cancer | 100% | 100% | 50% | 0% | 0% |
| diabetes | 100% | 100% | 0% | 0% | 0% |
| digits | 100% | 100% | 50% | 0% | 0% |
| synthetic | 100% | 100% | 40% | 0% | 0% |

target_encoding, by rows per category:

| Dataset | 2 | 3 | 5 | 10 | 25 |
| --- | --- | --- | --- | --- | --- |
| breast_cancer | 100% | 100% | 100% | 100% | 100% |
| diabetes | 90% | 100% | 100% | 100% | 100% |
| digits | 100% | 100% | 100% | 100% | 100% |
| synthetic | 90% | 100% | 100% | 100% | 100% |


## Clean bases (nothing planted)

| Dataset | Score | Leaks flagged | Reported inflation |
| --- | --- | --- | --- |
| breast_cancer | 0.992 | none | 0.000 (largest) |
| digits | 0.978 | hidden | 0.010 (largest) |
| diabetes | 0.385 | none | 0.000 (largest) |
| synthetic | 0.945 | none | 0.000 (largest) |

## Recovery of the true inflation

True inflation = leaky score minus the clean twin's score (the average of several leak-free splits for leaks fixed by a new split). Coverage: share of runs whose interval contains it.

| Planted | Runs | Median abs. error | Coverage | Coverage, one split | Interval |
| --- | --- | --- | --- | --- | --- |
| id | 80 | 0.000 | 98% (80) | 98% (80) | bca, percentile |
| missing | 80 | 0.000 | 92% (80) | 92% (80) | bca, percentile |
| several | 160 | 0.000 | 100% (160) | 95% (160) | percentile |
| tenc | 80 | 0.005 | 100% (80) | 98% (80) | percentile |

## Ranking: strong leak gets the larger share


## Interactions

- id_leakage|missingness_proxy: median +0.018, negative in 5% of 40 runs
- id_leakage|target_encoding: median +0.007, negative in 10% of 40 runs
- missingness_proxy|target_encoding: median +0.003, negative in 22% of 40 runs
- group_leakage|target_encoding: median +0.017, negative in 5% of 40 runs
- target_proxy|missingness_proxy: median +0.026, negative in 12% of 40 runs
- target_proxy|exact_duplicates: median +0.014, negative in 5% of 40 runs
- hidden_groups|id_leakage: median -0.005, negative in 100% of 1 runs
- hidden_groups|missingness_proxy: median +0.008, negative in 0% of 2 runs
- hidden_groups|target_encoding: median -0.000, negative in 100% of 1 runs

## Order dependence of one-at-a-time attribution

- Median largest change in a leak's credit across orders: 46% of the total inflation (90th percentile 91%, 160 runs with 2+ leaks)
- Shapley values add up to the inflation in every run (largest gap 1.1e-16)

## Inflation by scenario (mean over seeds)

| Dataset | Scenario | Inflation | True inflation | Corrected |
| --- | --- | --- | --- | --- |
| breast_cancer | clean | +0.000 | +0.000 | 0.992 |
| breast_cancer | id:low | +0.001 | +0.001 | 0.992 |
| breast_cancer | id:high | +0.008 | +0.008 | 0.992 |
| breast_cancer | id:control | +0.000 | -0.000 | 0.992 |
| breast_cancer | missing:low | +0.003 | +0.003 | 0.992 |
| breast_cancer | missing:high | +0.005 | +0.005 | 0.992 |
| breast_cancer | missing:control | +0.000 | -0.000 | 0.992 |
| breast_cancer | tenc:low | -0.001 | +0.000 | 0.993 |
| breast_cancer | tenc:high | +0.002 | +0.002 | 0.992 |
| breast_cancer | tenc:control | +0.000 | -0.005 | 0.987 |
| breast_cancer | id:high+missing:high+tenc:high | +0.008 | +0.008 | 0.992 |
| breast_cancer | group:high+tenc:high | +0.010 | +0.008 | 0.990 |
| breast_cancer | missing:high+proxy:high | +0.007 | +0.007 | 0.992 |
| breast_cancer | dup:high+id:high | +0.008 | +0.008 | 0.992 |
| digits | clean | +0.001 | +0.000 | 0.977 |
| digits | id:low | +0.004 | +0.003 | 0.977 |
| digits | id:high | +0.019 | +0.019 | 0.978 |
| digits | id:control | +0.000 | +0.000 | 0.978 |
| digits | missing:low | +0.007 | +0.006 | 0.977 |
| digits | missing:high | +0.011 | +0.010 | 0.977 |
| digits | missing:control | +0.000 | +0.000 | 0.978 |
| digits | tenc:low | +0.002 | -0.000 | 0.976 |
| digits | tenc:high | +0.004 | +0.003 | 0.977 |
| digits | tenc:control | -0.016 | -0.139 | 0.854 |
| digits | id:high+missing:high+tenc:high | +0.020 | +0.019 | 0.977 |
| digits | group:high+tenc:high | +0.022 | +0.017 | 0.978 |
| digits | missing:high+proxy:high | +0.022 | +0.022 | 0.978 |
| digits | dup:high+id:high | +0.020 | +0.020 | 0.978 |
| diabetes | clean | +0.000 | +0.000 | 0.385 |
| diabetes | id:low | +0.080 | +0.088 | 0.393 |
| diabetes | id:high | +0.571 | +0.571 | 0.385 |
| diabetes | id:control | +0.000 | +0.014 | 0.399 |
| diabetes | missing:low | +0.057 | +0.118 | 0.447 |
| diabetes | missing:high | +0.188 | +0.188 | 0.385 |
| diabetes | missing:control | +0.000 | -0.004 | 0.381 |
| diabetes | tenc:low | +0.019 | +0.042 | 0.409 |
| diabetes | tenc:high | +0.110 | +0.111 | 0.386 |
| diabetes | tenc:control | +0.000 | -0.149 | 0.236 |
| diabetes | id:high+missing:high+tenc:high | +0.573 | +0.573 | 0.386 |
| diabetes | group:high+tenc:high | +0.552 | +0.517 | 0.349 |
| diabetes | missing:high+proxy:high | +0.483 | +0.484 | 0.386 |
| diabetes | dup:high+id:high | +0.582 | +0.582 | 0.385 |
| synthetic | clean | +0.000 | +0.000 | 0.945 |
| synthetic | id:low | +0.004 | +0.004 | 0.945 |
| synthetic | id:high | +0.054 | +0.054 | 0.945 |
| synthetic | id:control | +0.000 | +0.008 | 0.952 |
| synthetic | missing:low | +0.016 | +0.017 | 0.946 |
| synthetic | missing:high | +0.039 | +0.039 | 0.945 |
| synthetic | missing:control | +0.000 | +0.000 | 0.945 |
| synthetic | tenc:low | +0.005 | +0.005 | 0.944 |
| synthetic | tenc:high | +0.027 | +0.028 | 0.945 |
| synthetic | tenc:control | +0.000 | -0.129 | 0.816 |
| synthetic | id:high+missing:high+tenc:high | +0.054 | +0.054 | 0.945 |
| synthetic | group:high+tenc:high | +0.054 | +0.048 | 0.946 |
| synthetic | missing:high+proxy:high | +0.055 | +0.055 | 0.945 |
| synthetic | dup:high+id:high | +0.055 | +0.055 | 0.945 |

Median run time 2.4 s, at most 8 model fits per audit.