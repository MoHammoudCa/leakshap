# LeakBench summary

1400 audits over 10 datasets.

## Detection

| Leak | Detected when planted | Flagged when not planted |
| --- | --- | --- |
| exact_duplicates | 100% (100 runs) | 0% (1300 runs) |
| group_leakage | 100% (80 runs) | 0% (1320 runs) |
| temporal_leakage | 100% (20 runs) | 0% (1380 runs) |
| target_proxy | 100% (100 runs) | 0% (1300 runs) |

Genuine features also flagged as possible proxies (left for the user to review, never dropped): abalone 0.1, appliances 0.1, bike 0.1, breast_cancer 5.3, diabetes 0.1, digits 0.1, har 0.3, parkinsons 0.1, synthetic 0.1, wine 0.1 per audit on average.

## ID, missingness and target-encoding leaks

Detected: the planted column is flagged by its own check. Caught elsewhere: another column check flagged it, so it could still be dropped. Other columns: genuine columns the check flagged, per audit.

| Leak | Detected, strong | Detected, weak | Caught elsewhere | Other columns flagged |
| --- | --- | --- | --- | --- |
| id_leakage | 67% (300 runs) | 77% (100 runs) | 25% | 0.00 |
| missingness_proxy | 90% (300 runs) | 55% (100 runs) | 0% | 0.00 |
| target_encoding | 100% (300 runs) | 100% (100 runs) | 0% | 0.00 |

## Controls

Harmless look-alikes that must not be flagged. Score change: the control's score minus its clean twin's (median), which shows what the look-alike column itself does to the model.

| Check | Control flagged | Control | Score change |
| --- | --- | --- | --- |
| id_leakage | 0% (100 runs) | record numbers in random order | +0.000 |
| missingness_proxy | 0% (100 runs) | cells emptied at random | -0.000 |
| target_encoding | 5% (100 runs) | an encoding computed from training rows only | -0.109 |

## Detection as the new leaks get weaker

id_leakage, by noise in the record order:

| Dataset | 0.05 | 0.2 | 0.5 | 1.0 | 2.0 |
| --- | --- | --- | --- | --- | --- |
| abalone | 100% | 100% | 70% | 0% | 0% |
| appliances | 100% | 100% | 0% | 0% | 0% |
| bike | 100% | 100% | 90% | 0% | 0% |
| breast_cancer | 100% | 100% | 100% | 40% | 0% |
| diabetes | 100% | 100% | 80% | 0% | 0% |
| digits | 100% | 100% | 100% | 10% | 0% |
| har | 100% | 100% | 100% | 40% | 10% |
| parkinsons | 100% | 100% | 30% | 0% | 0% |
| synthetic | 100% | 100% | 100% | 40% | 10% |
| wine | 100% | 100% | 100% | 40% | 10% |

missingness_proxy, by gap between the shares of empty cells:

| Dataset | 0.9 | 0.7 | 0.5 | 0.3 | 0.1 |
| --- | --- | --- | --- | --- | --- |
| abalone | 100% | 50% | 0% | 0% | 0% |
| appliances | 20% | 0% | 0% | 0% | 0% |
| bike | 100% | 80% | 0% | 0% | 0% |
| breast_cancer | 100% | 100% | 50% | 0% | 0% |
| diabetes | 100% | 100% | 0% | 0% | 0% |
| digits | 100% | 100% | 50% | 0% | 0% |
| har | 100% | 100% | 60% | 0% | 0% |
| parkinsons | 100% | 30% | 0% | 0% | 0% |
| synthetic | 100% | 100% | 40% | 0% | 0% |
| wine | 100% | 100% | 50% | 0% | 0% |

target_encoding, by rows per category:

| Dataset | 2 | 3 | 5 | 10 | 25 |
| --- | --- | --- | --- | --- | --- |
| abalone | 100% | 100% | 100% | 100% | 100% |
| appliances | 100% | 100% | 100% | 100% | 100% |
| bike | 100% | 100% | 100% | 100% | 100% |
| breast_cancer | 100% | 100% | 100% | 100% | 100% |
| diabetes | 90% | 100% | 100% | 100% | 100% |
| digits | 100% | 100% | 100% | 100% | 100% |
| har | 100% | 100% | 100% | 100% | 100% |
| parkinsons | 100% | 100% | 100% | 100% | 100% |
| synthetic | 90% | 100% | 100% | 100% | 100% |
| wine | 100% | 100% | 100% | 100% | 100% |


## Clean bases (nothing planted)

| Dataset | Score | Leaks flagged | Reported inflation |
| --- | --- | --- | --- |
| breast_cancer | 0.992 | none | 0.000 (largest) |
| digits | 0.978 | hidden | 0.010 (largest) |
| diabetes | 0.385 | none | 0.000 (largest) |
| synthetic | 0.945 | none | 0.000 (largest) |
| parkinsons | -0.696 | none | 0.000 (largest) |
| har | 0.964 | none | 0.000 (largest) |
| bike | 0.797 | none | 0.000 (largest) |
| appliances | -0.120 | none | 0.000 (largest) |
| wine | 0.796 | near | 0.002 (largest) |
| abalone | 0.453 | none | 0.000 (largest) |

## Recovery of the true inflation

True inflation = leaky score minus the clean twin's score (the average of several leak-free splits for leaks fixed by a new split). Coverage: share of runs whose interval contains it.

| Planted | Runs | Median abs. error | Coverage | Coverage, one split | Interval |
| --- | --- | --- | --- | --- | --- |
| id | 200 | 0.000 | 88% (200) | 88% (200) | bca, percentile |
| missing | 200 | 0.000 | 73% (200) | 73% (200) | bca, percentile |
| several | 400 | 0.000 | 99% (400) | 94% (400) | percentile |
| tenc | 200 | 0.010 | 100% (200) | 98% (200) | percentile |

## Recovery, found and missed apart

A missed leak cannot be measured: its share of the inflation is reported as zero. The first row shows how well the tool measures the leaks it finds, the second what a miss costs, the third both together.

| Runs | Number | Median abs. error | Coverage | Coverage, one split |
| --- | --- | --- | --- | --- |
| Every planted leak detected | 901 | 0.000 | 99.9% | 97.8% |
| A planted leak missed | 99 | 0.121 | 18.2% | 15.2% |
| All runs with a planted leak | 1000 | 0.000 | 91.8% | 89.6% |

## Planted rows found

A check can raise its flag on a few rows and still miss most of what was planted. Found: the share of the planted rows that the leak's own check flagged (median over runs). Other rows: rows it flagged that were not planted for it (median).

| Leak | Dataset | Runs | Planted rows found | Other rows flagged |
| --- | --- | --- | --- | --- |
| exact_duplicates | breast_cancer | 10 | 100% | 0 |
| exact_duplicates | digits | 10 | 100% | 0 |
| exact_duplicates | diabetes | 10 | 100% | 0 |
| exact_duplicates | synthetic | 10 | 100% | 0 |
| exact_duplicates | parkinsons | 10 | 100% | 0 |
| exact_duplicates | har | 10 | 100% | 0 |
| exact_duplicates | bike | 10 | 100% | 0 |
| exact_duplicates | appliances | 10 | 100% | 0 |
| exact_duplicates | wine | 10 | 100% | 0 |
| exact_duplicates | abalone | 10 | 100% | 0 |

## The planted proxy: alone, with it, without it

Scenarios with the proxy as the only planted leak. Alone: the planted column scored on its own. With it: all features together. Without it: all the other features. Medians over runs, all measured as the proxy check measures (training rows, its folds).

| Dataset | Runs | Found | Alone | With it | Without it |
| --- | --- | --- | --- | --- | --- |

## Ranking: strong leak gets the larger share


## Interactions

- id_leakage|missingness_proxy: median +0.035, negative in 8% of 90 runs
- id_leakage|target_encoding: median +0.029, negative in 13% of 100 runs
- missingness_proxy|target_encoding: median +0.007, negative in 20% of 90 runs
- group_leakage|target_encoding: median +0.066, negative in 8% of 80 runs
- target_proxy|missingness_proxy: median +0.038, negative in 12% of 90 runs
- target_proxy|exact_duplicates: median +0.041, negative in 2% of 99 runs
- hidden_groups|id_leakage: median -0.025, negative in 100% of 2 runs
- hidden_groups|missingness_proxy: median +0.003, negative in 33% of 3 runs
- hidden_groups|target_encoding: median -0.014, negative in 100% of 2 runs
- temporal_leakage|target_encoding: median +0.083, negative in 15% of 20 runs
- missingness_proxy|near_duplicates: median +0.002, negative in 0% of 1 runs

## Order dependence of one-at-a-time attribution

- Median largest change in a leak's credit across orders: 43% of the total inflation (90th percentile 88%, 400 runs with 2+ leaks)
- Shapley values add up to the inflation in every run (largest gap 2.2e-16)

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
| parkinsons | clean | +0.000 | +0.000 | -0.696 |
| parkinsons | id:low | +0.080 | +0.328 | -0.447 |
| parkinsons | id:high | +1.636 | +1.636 | -0.696 |
| parkinsons | id:control | +0.000 | -0.007 | -0.703 |
| parkinsons | missing:low | +0.000 | +0.308 | -0.388 |
| parkinsons | missing:high | +0.753 | +0.753 | -0.696 |
| parkinsons | missing:control | +0.000 | +0.020 | -0.675 |
| parkinsons | tenc:low | +0.096 | +0.096 | -0.695 |
| parkinsons | tenc:high | +0.388 | +0.417 | -0.666 |
| parkinsons | tenc:control | +0.000 | +0.101 | -0.595 |
| parkinsons | id:high+missing:high+tenc:high | +1.607 | +1.636 | -0.666 |
| parkinsons | group:high+tenc:high | +1.066 | +1.234 | -0.554 |
| parkinsons | missing:high+proxy:high | +1.491 | +1.491 | -0.696 |
| parkinsons | dup:high+id:high | +1.655 | +1.655 | -0.696 |
| har | clean | +0.000 | +0.000 | 0.964 |
| har | id:low | +0.004 | +0.004 | 0.964 |
| har | id:high | +0.034 | +0.034 | 0.964 |
| har | id:control | +0.000 | +0.000 | 0.964 |
| har | missing:low | +0.006 | +0.006 | 0.964 |
| har | missing:high | +0.023 | +0.023 | 0.964 |
| har | missing:control | +0.000 | -0.001 | 0.964 |
| har | tenc:low | +0.001 | -0.001 | 0.963 |
| har | tenc:high | +0.007 | +0.007 | 0.964 |
| har | tenc:control | +0.000 | -0.049 | 0.916 |
| har | id:high+missing:high+tenc:high | +0.035 | +0.034 | 0.964 |
| har | group:high+tenc:high | +0.019 | +0.026 | 0.961 |
| har | missing:high+proxy:high | +0.035 | +0.035 | 0.964 |
| har | dup:high+id:high | +0.034 | +0.034 | 0.964 |
| bike | clean | +0.000 | +0.000 | 0.797 |
| bike | id:low | -0.017 | -0.025 | 0.789 |
| bike | id:high | +0.143 | +0.143 | 0.797 |
| bike | id:control | +0.000 | -0.014 | 0.783 |
| bike | missing:low | -0.003 | -0.012 | 0.788 |
| bike | missing:high | -0.001 | -0.001 | 0.797 |
| bike | missing:control | +0.000 | -0.011 | 0.787 |
| bike | tenc:low | -0.005 | -0.018 | 0.783 |
| bike | tenc:high | -0.002 | -0.012 | 0.787 |
| bike | tenc:control | +0.000 | -0.145 | 0.652 |
| bike | id:high+missing:high+tenc:high | +0.142 | +0.142 | 0.797 |
| bike | temporal:high+tenc:high | +0.051 | +0.022 | 0.769 |
| bike | missing:high+proxy:high | +0.115 | +0.115 | 0.797 |
| bike | dup:high+id:high | +0.155 | +0.155 | 0.797 |
| appliances | clean | +0.000 | +0.000 | -0.120 |
| appliances | id:low | +0.000 | +0.137 | 0.018 |
| appliances | id:high | +0.833 | +0.833 | -0.120 |
| appliances | id:control | +0.000 | +0.014 | -0.105 |
| appliances | missing:low | +0.000 | +0.088 | -0.031 |
| appliances | missing:high | +0.000 | +0.147 | 0.027 |
| appliances | missing:control | +0.000 | -0.004 | -0.124 |
| appliances | tenc:low | +0.164 | +0.147 | -0.136 |
| appliances | tenc:high | +0.325 | +0.326 | -0.119 |
| appliances | tenc:control | +0.000 | -0.034 | -0.153 |
| appliances | id:high+missing:high+tenc:high | +0.747 | +0.890 | 0.023 |
| appliances | temporal:high+tenc:high | +0.376 | +0.352 | -0.144 |
| appliances | missing:high+proxy:high | +0.789 | +0.935 | 0.027 |
| appliances | dup:high+id:high | +0.803 | +0.898 | -0.025 |
| wine | clean | +0.000 | +0.000 | 0.796 |
| wine | id:low | +0.052 | +0.052 | 0.796 |
| wine | id:high | +0.202 | +0.202 | 0.796 |
| wine | id:control | +0.000 | -0.014 | 0.782 |
| wine | missing:low | +0.099 | +0.099 | 0.796 |
| wine | missing:high | +0.159 | +0.158 | 0.796 |
| wine | missing:control | +0.000 | +0.007 | 0.803 |
| wine | tenc:low | +0.020 | +0.026 | 0.802 |
| wine | tenc:high | +0.119 | +0.115 | 0.793 |
| wine | tenc:control | -0.096 | -0.178 | 0.714 |
| wine | id:high+missing:high+tenc:high | +0.206 | +0.202 | 0.793 |
| wine | group:high+tenc:high | +0.212 | +0.206 | 0.786 |
| wine | missing:high+proxy:high | +0.202 | +0.202 | 0.796 |
| wine | dup:high+id:high | +0.202 | +0.202 | 0.796 |
| abalone | clean | +0.000 | +0.000 | 0.453 |
| abalone | id:low | +0.027 | +0.030 | 0.456 |
| abalone | id:high | +0.433 | +0.433 | 0.453 |
| abalone | id:control | +0.000 | -0.012 | 0.441 |
| abalone | missing:low | +0.000 | +0.042 | 0.495 |
| abalone | missing:high | +0.095 | +0.095 | 0.453 |
| abalone | missing:control | +0.000 | +0.002 | 0.455 |
| abalone | tenc:low | +0.003 | +0.010 | 0.459 |
| abalone | tenc:high | +0.080 | +0.083 | 0.456 |
| abalone | tenc:control | +0.000 | -0.126 | 0.327 |
| abalone | id:high+missing:high+tenc:high | +0.432 | +0.436 | 0.456 |
| abalone | group:high+tenc:high | +0.471 | +0.381 | 0.357 |
| abalone | missing:high+proxy:high | +0.412 | +0.412 | 0.453 |
| abalone | dup:high+id:high | +0.457 | +0.457 | 0.453 |

Median run time 1.4 s, at most 16 model fits per audit.