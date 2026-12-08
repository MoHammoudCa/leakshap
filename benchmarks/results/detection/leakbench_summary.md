# LeakBench summary

1040 audits over 10 datasets.

## Detection

| Leak | Detected when planted | Flagged when not planted |
| --- | --- | --- |
| exact_duplicates | 100% (390 runs) | 0% (590 runs) |
| near_duplicates | 100% (100 runs) | 9% (880 runs) |
| group_leakage | 100% (290 runs) | 0% (690 runs) |
| hidden_groups | 50% (40 runs) | 0% (940 runs) |
| temporal_leakage | 100% (60 runs) | 0% (920 runs) |
| target_proxy | 78% (360 runs) | 0% (620 runs) |
| oversampling | 81% (100 runs) | 0% (880 runs) |

Genuine features also flagged as possible proxies (left for the user to review, never dropped): abalone 0.0, appliances 0.0, bike 0.0, breast_cancer 4.9, diabetes 0.0, digits 0.0, har 0.3, parkinsons 0.0, synthetic 0.0, wine 0.1 per audit on average.

## Clean bases (nothing planted)

| Dataset | Score | Leaks flagged | Reported inflation |
| --- | --- | --- | --- |
| breast_cancer | 0.992 | none | 0.000 (largest) |
| digits | 0.981 | none | 0.000 (largest) |
| diabetes | 0.327 | none | 0.000 (largest) |
| synthetic | 0.948 | none | 0.000 (largest) |
| parkinsons | -0.227 | none | 0.000 (largest) |
| har | 0.967 | none | 0.000 (largest) |
| bike | 0.793 | none | 0.000 (largest) |
| appliances | -0.880 | none | 0.000 (largest) |
| wine | 0.767 | near | 0.009 (largest) |
| abalone | 0.433 | none | 0.000 (largest) |

## Recovery of the true inflation

True inflation = leaky score minus the clean twin's score (the average of several leak-free splits for leaks fixed by a new split). Coverage: share of runs whose interval contains it.

| Planted | Runs | Median abs. error | Coverage | Coverage, one split | Interval |
| --- | --- | --- | --- | --- | --- |
| dup | 100 | 0.000 | 100% (100) | 100% (100) | percentile |
| group | 80 | 0.023 | 100% (80) | 94% (80) | percentile |
| hidden | 20 | 0.041 | 50% (20) | 50% (20) | bca, percentile |
| near | 100 | 0.000 | 100% (100) | 100% (100) | percentile |
| proxy | 100 | 0.000 | 98% (100) | 98% (100) | bca, percentile |
| several | 410 | 0.018 | 83% (410) | 75% (410) | percentile |
| smote | 50 | 0.003 | 80% (50) | 74% (50) | bca, percentile |
| temporal | 20 | 0.029 | 100% (20) | 100% (20) | percentile |

## Recovery, found and missed apart

A missed leak cannot be measured: its share of the inflation is reported as zero. The first row shows how well the tool measures the leaks it finds, the second what a miss costs, the third both together.

| Runs | Number | Median abs. error | Coverage | Coverage, one split |
| --- | --- | --- | --- | --- |
| Every planted leak detected | 762 | 0.002 | 97.2% | 91.6% |
| A planted leak missed | 118 | 0.025 | 39.0% | 41.5% |
| All runs with a planted leak | 880 | 0.004 | 89.4% | 84.9% |

## Planted rows found

A check can raise its flag on a few rows and still miss most of what was planted. Found: the share of the planted rows that the leak's own check flagged (median over runs). Other rows: rows it flagged that were not planted for it (median).

| Leak | Dataset | Runs | Planted rows found | Other rows flagged |
| --- | --- | --- | --- | --- |
| exact_duplicates | breast_cancer | 50 | 100% | 0 |
| exact_duplicates | digits | 50 | 100% | 0 |
| exact_duplicates | diabetes | 40 | 100% | 0 |
| exact_duplicates | synthetic | 50 | 100% | 0 |
| exact_duplicates | parkinsons | 20 | 100% | 0 |
| exact_duplicates | har | 30 | 100% | 0 |
| exact_duplicates | bike | 30 | 100% | 0 |
| exact_duplicates | appliances | 30 | 100% | 0 |
| exact_duplicates | wine | 50 | 100% | 0 |
| exact_duplicates | abalone | 40 | 100% | 0 |
| near_duplicates | breast_cancer | 10 | 100% | 0 |
| near_duplicates | digits | 10 | 100% | 0 |
| near_duplicates | diabetes | 10 | 100% | 0 |
| near_duplicates | synthetic | 10 | 100% | 0 |
| near_duplicates | parkinsons | 10 | 100% | 0 |
| near_duplicates | har | 10 | 100% | 0 |
| near_duplicates | bike | 10 | 95% | 0 |
| near_duplicates | appliances | 10 | 100% | 0 |
| near_duplicates | wine | 10 | 100% | 0 |
| near_duplicates | abalone | 10 | 82% | 0 |
| oversampling | breast_cancer | 20 | 78% | 32 |
| oversampling | digits | 18 | 97% | 1 |
| oversampling | synthetic | 20 | 99% | 124 |
| oversampling | har | 20 | 0% | 0 |
| oversampling | wine | 20 | 94% | 106 |

## The planted proxy: alone, with it, without it

Scenarios with the proxy as the only planted leak. Alone: the planted column scored on its own. With it: all features together. Without it: all the other features. Medians over runs, all measured as the proxy check measures (training rows, its folds).

| Dataset | Runs | Found | Alone | With it | Without it |
| --- | --- | --- | --- | --- | --- |
| breast_cancer | 10 | 100% (10) | 0.995 | 0.996 | 0.989 |
| digits | 10 | 100% (10) | 0.994 | 0.997 | 0.980 |
| diabetes | 10 | 100% (10) | 0.848 | 0.843 | 0.390 |
| synthetic | 10 | 100% (10) | 1.000 | 0.998 | 0.947 |
| parkinsons | 10 | 100% (10) | 0.763 | 0.704 | -0.913 |
| har | 10 | 100% (10) | 0.994 | 0.997 | 0.950 |
| bike | 20 | 100% (20) | 0.844 | 0.902 | 0.856 |
| appliances | 20 | 90% (20) | 0.752 | 0.804 | 0.074 |
| wine | 10 | 100% (10) | 1.000 | 0.998 | 0.801 |
| abalone | 10 | 100% (10) | 0.799 | 0.829 | 0.433 |

## Ranking: strong leak gets the larger share

- dup strong, proxy weak: correct ranking in 94% of 80 runs
- proxy strong, dup weak: correct ranking in 97% of 60 runs

## Interactions

- group_leakage|exact_duplicates: median +0.003, negative in 14% of 130 runs
- target_proxy|exact_duplicates: median +0.009, negative in 2% of 63 runs
- group_leakage|target_proxy: median +0.139, negative in 2% of 80 runs
- oversampling|near_duplicates: median +0.000, negative in 49% of 78 runs
- group_leakage|oversampling: median +0.004, negative in 7% of 42 runs
- group_leakage|near_duplicates: median +0.000, negative in 5% of 41 runs
- oversampling|exact_duplicates: median +0.001, negative in 14% of 42 runs
- exact_duplicates|near_duplicates: median +0.000, negative in 2% of 42 runs
- hidden_groups|target_proxy: median +0.956, negative in 0% of 12 runs
- hidden_groups|exact_duplicates: median -0.001, negative in 100% of 1 runs
- temporal_leakage|exact_duplicates: median -0.015, negative in 70% of 20 runs
- temporal_leakage|target_proxy: median +0.085, negative in 15% of 20 runs

## Order dependence of one-at-a-time attribution

- Median largest change in a leak's credit across orders: 17% of the total inflation (90th percentile 100%, 410 runs with 2+ leaks)
- Shapley values add up to the inflation in every run (largest gap 2.2e-16)

## Interaction experiment: a natural leak kept, a second leak planted on top

| Dataset | Planted | Natural leak flagged | True interaction | Estimated | Error | Runs |
| --- | --- | --- | --- | --- | --- | --- |
| bike | dup:high | 100% | +0.039 | +0.020 | 0.014 | 10 |
| bike | temporal:high | 100% | +0.060 | +0.023 | 0.043 | 10 |
| parkinsons | dup:high | 100% | +0.321 | +0.321 | 0.000 | 10 |
| parkinsons | group:high | 100% | +0.711 | +0.963 | 0.256 | 10 |

Error: median absolute difference over seeds. A negative interaction means fixing either leak alone already removes part of what the other inflates.

## Inflation by scenario (mean over seeds)

| Dataset | Scenario | Inflation | True inflation | Corrected |
| --- | --- | --- | --- | --- |
| breast_cancer | clean | +0.000 | +0.000 | 0.992 |
| breast_cancer | dup:high | +0.003 | +0.003 | 0.992 |
| breast_cancer | near:high | +0.003 | +0.003 | 0.992 |
| breast_cancer | group:high | +0.010 | +0.010 | 0.990 |
| breast_cancer | proxy:high | +0.008 | +0.008 | 0.992 |
| breast_cancer | dup:high+group:high | +0.006 | +0.010 | 0.994 |
| breast_cancer | dup:high+proxy:low | +0.002 | +0.005 | 0.995 |
| breast_cancer | dup:low+proxy:high | +0.008 | +0.008 | 0.992 |
| breast_cancer | group:high+proxy:high | +0.010 | +0.010 | 0.990 |
| breast_cancer | smote:high | +0.003 | +0.005 | 0.993 |
| breast_cancer | dup:high+group:high+smote:high | +0.002 | +0.010 | 0.998 |
| digits | clean | +0.000 | +0.000 | 0.981 |
| digits | dup:high | +0.009 | +0.009 | 0.981 |
| digits | near:high | +0.009 | +0.009 | 0.981 |
| digits | group:high | +0.022 | +0.016 | 0.978 |
| digits | proxy:high | +0.018 | +0.017 | 0.980 |
| digits | dup:high+group:high | +0.011 | +0.016 | 0.989 |
| digits | dup:high+proxy:low | +0.008 | +0.010 | 0.983 |
| digits | dup:low+proxy:high | +0.020 | +0.018 | 0.979 |
| digits | group:high+proxy:high | +0.022 | +0.016 | 0.978 |
| digits | smote:high | +0.000 | +0.001 | 0.981 |
| digits | dup:high+group:high+smote:high | +0.008 | +0.016 | 0.992 |
| diabetes | clean | +0.000 | +0.000 | 0.327 |
| diabetes | dup:high | +0.171 | +0.171 | 0.327 |
| diabetes | near:high | +0.169 | +0.169 | 0.327 |
| diabetes | group:high | +0.600 | +0.561 | 0.341 |
| diabetes | proxy:high | +0.523 | +0.523 | 0.327 |
| diabetes | dup:high+group:high | +0.485 | +0.573 | 0.468 |
| diabetes | dup:high+proxy:low | +0.146 | +0.285 | 0.466 |
| diabetes | dup:low+proxy:high | +0.534 | +0.534 | 0.327 |
| diabetes | group:high+proxy:high | +0.591 | +0.553 | 0.341 |
| synthetic | clean | +0.000 | +0.000 | 0.948 |
| synthetic | dup:high | +0.021 | +0.021 | 0.948 |
| synthetic | near:high | +0.020 | +0.020 | 0.948 |
| synthetic | group:high | +0.055 | +0.050 | 0.945 |
| synthetic | proxy:high | +0.050 | +0.050 | 0.948 |
| synthetic | dup:high+group:high | +0.038 | +0.050 | 0.962 |
| synthetic | dup:high+proxy:low | +0.013 | +0.032 | 0.967 |
| synthetic | dup:low+proxy:high | +0.050 | +0.050 | 0.948 |
| synthetic | group:high+proxy:high | +0.055 | +0.050 | 0.945 |
| synthetic | smote:high | +0.036 | +0.043 | 0.954 |
| synthetic | dup:high+group:high+smote:high | +0.029 | +0.050 | 0.971 |
| parkinsons | clean | +0.000 | +0.000 | -0.227 |
| parkinsons | dup:high | +0.354 | +0.354 | -0.227 |
| parkinsons | near:high | +0.346 | +0.346 | -0.227 |
| parkinsons | group:high | +1.082 | +1.296 | -0.516 |
| parkinsons | hidden:high | +1.258 | +1.296 | -0.692 |
| parkinsons | proxy:high | +1.024 | +1.024 | -0.227 |
| parkinsons | dup:high+group:high | +0.928 | +1.405 | -0.253 |
| parkinsons | group:high+proxy:high | +1.382 | +1.595 | -0.516 |
| parkinsons | hidden:high+proxy:high | +1.558 | +1.595 | -0.692 |
| har | clean | +0.000 | +0.000 | 0.967 |
| har | dup:high | +0.015 | +0.015 | 0.967 |
| har | near:high | +0.014 | +0.014 | 0.967 |
| har | group:high | +0.022 | +0.021 | 0.956 |
| har | hidden:high | +0.000 | +0.021 | 0.978 |
| har | proxy:high | +0.031 | +0.031 | 0.967 |
| har | dup:high+group:high | +0.029 | +0.031 | 0.959 |
| har | group:high+proxy:high | +0.044 | +0.042 | 0.956 |
| har | hidden:high+proxy:high | +0.021 | +0.042 | 0.978 |
| har | smote:high | +0.003 | +0.003 | 0.967 |
| har | dup:high+group:high+smote:high | +0.025 | +0.032 | 0.965 |
| bike | clean | +0.000 | +0.000 | 0.793 |
| bike | dup:high | +0.043 | +0.043 | 0.793 |
| bike | near:high | +0.040 | +0.043 | 0.795 |
| bike | temporal:high | +0.082 | +0.071 | 0.781 |
| bike | proxy:high | +0.106 | +0.106 | 0.793 |
| bike | dup:high+temporal:high | +0.086 | +0.098 | 0.805 |
| bike | proxy:high+temporal:high | +0.131 | +0.119 | 0.781 |
| bike | dup:high+proxy:low | +0.056 | +0.026 | 0.763 |
| appliances | clean | +0.000 | +0.000 | -0.880 |
| appliances | dup:high | +0.972 | +0.972 | -0.880 |
| appliances | near:high | +0.948 | +0.948 | -0.880 |
| appliances | temporal:high | +0.969 | +1.006 | -0.843 |
| appliances | proxy:high | +0.986 | +1.631 | -0.235 |
| appliances | dup:high+temporal:high | +0.665 | +1.202 | -0.343 |
| appliances | proxy:high+temporal:high | +1.642 | +1.679 | -0.843 |
| appliances | dup:high+proxy:low | +0.651 | +1.253 | -0.277 |
| wine | clean | -0.001 | +0.000 | 0.768 |
| wine | dup:high | +0.076 | +0.077 | 0.768 |
| wine | near:high | +0.075 | +0.076 | 0.768 |
| wine | group:high | +0.201 | +0.213 | 0.799 |
| wine | proxy:high | +0.230 | +0.230 | 0.767 |
| wine | dup:high+group:high | +0.127 | +0.213 | 0.873 |
| wine | dup:high+proxy:low | +0.071 | +0.164 | 0.861 |
| wine | dup:low+proxy:high | +0.230 | +0.230 | 0.767 |
| wine | group:high+proxy:high | +0.201 | +0.212 | 0.799 |
| wine | smote:high | +0.158 | +0.183 | 0.793 |
| wine | dup:high+group:high+smote:high | +0.080 | +0.213 | 0.920 |
| abalone | clean | +0.000 | +0.000 | 0.433 |
| abalone | dup:high | +0.116 | +0.116 | 0.433 |
| abalone | near:high | +0.084 | +0.106 | 0.456 |
| abalone | group:high | +0.456 | +0.409 | 0.409 |
| abalone | proxy:high | +0.399 | +0.399 | 0.433 |
| abalone | dup:high+group:high | +0.364 | +0.430 | 0.523 |
| abalone | dup:high+proxy:low | +0.097 | +0.197 | 0.534 |
| abalone | dup:low+proxy:high | +0.408 | +0.408 | 0.433 |
| abalone | group:high+proxy:high | +0.519 | +0.472 | 0.409 |

## Proxy detection by noise level (noise in units of the target's standard deviation)

| Dataset | 0.2 | 0.3 | 0.4 | 0.6 | 0.8 | 1.0 | 1.5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| abalone | 100% | 100% | 100% | 80% | 20% | 0% | 0% |
| appliances | 100% | 90% | 80% | 80% | 70% | 70% | 0% |
| bike | 100% | 100% | 100% | 0% | 0% | 0% | 0% |
| breast_cancer | 100% | 100% | 100% | 100% | 70% | 0% | 0% |
| diabetes | 100% | 100% | 100% | 100% | 30% | 0% | 0% |
| digits | 100% | 100% | 100% | 100% | 90% | 0% | 0% |
| har | 100% | 100% | 100% | 100% | 90% | 10% | 0% |
| parkinsons | 100% | 100% | 100% | 90% | 10% | 0% | 0% |
| synthetic | 100% | 100% | 100% | 100% | 100% | 90% | 0% |
| wine | 100% | 100% | 100% | 100% | 100% | 100% | 30% |

## Near copies found as their noise grows

Noise as a share of each numeric feature's spread. The share of planted copies found, over all seeds.

| Dataset | 0.005 | 0.01 | 0.02 | 0.03 | 0.05 | 0.1 |
| --- | --- | --- | --- | --- | --- | --- |
| breast_cancer | 100% | 100% | 100% | 100% | 6% | 0% |
| digits | 100% | 100% | 100% | 100% | 81% | 0% |
| diabetes | 100% | 100% | 100% | 99% | 36% | 0% |
| synthetic | 100% | 100% | 100% | 99% | 44% | 1% |
| parkinsons | 100% | 100% | 95% | 35% | 0% | 0% |
| har | 100% | 100% | 100% | 100% | 79% | 0% |
| bike | 100% | 95% | 17% | 1% | 0% | 0% |
| appliances | 100% | 100% | 99% | 63% | 1% | 0% |
| wine | 100% | 100% | 100% | 95% | 19% | 0% |
| abalone | 100% | 81% | 6% | 1% | 0% | 0% |

6 ordinary rows flagged as a near copy, in 6 of 600 sweep runs.

Median run time 1.8 s, at most 4 model fits per audit.