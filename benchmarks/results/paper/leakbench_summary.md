# LeakBench summary

1040 audits over 10 datasets.

## Detection

| Leak | Detected when planted | Flagged when not planted |
| --- | --- | --- |
| exact_duplicates | 100% (390 runs) | 0% (590 runs) |
| near_duplicates | 100% (100 runs) | 10% (880 runs) |
| group_leakage | 100% (290 runs) | 0% (690 runs) |
| hidden_groups | 50% (40 runs) | 0% (940 runs) |
| temporal_leakage | 100% (60 runs) | 0% (920 runs) |
| target_proxy | 79% (360 runs) | 0% (620 runs) |
| oversampling | 86% (100 runs) | 0% (880 runs) |

Genuine features also flagged as possible proxies (left for the user to review, never dropped): abalone 0.0, appliances 0.0, bike 0.0, breast_cancer 5.2, diabetes 0.0, digits 0.0, har 0.7, parkinsons 0.0, synthetic 0.0, wine 0.0 per audit on average.

## Clean bases (nothing planted)

| Dataset | Score | Leaks flagged | Reported inflation |
| --- | --- | --- | --- |
| breast_cancer | 0.994 | none | 0.000 (largest) |
| digits | 0.987 | none | 0.000 (largest) |
| diabetes | 0.391 | none | 0.000 (largest) |
| synthetic | 0.946 | none | 0.000 (largest) |
| parkinsons | -0.541 | none | 0.000 (largest) |
| har | 0.943 | none | 0.000 (largest) |
| bike | 0.724 | none | 0.000 (largest) |
| appliances | -0.492 | none | 0.000 (largest) |
| wine | 0.779 | none | 0.000 (largest) |
| abalone | 0.439 | near | 0.019 (largest) |

## Recovery of the true inflation

True inflation = leaky score minus the clean twin's score (the average of several leak-free splits for leaks fixed by a new split). Coverage: share of runs whose interval contains it.

| Planted | Runs | Median abs. error | Coverage | Coverage, one split | Interval |
| --- | --- | --- | --- | --- | --- |
| dup | 100 | 0.000 | 100% (100) | 100% (100) | percentile |
| group | 80 | 0.019 | 100% (80) | 88% (80) | percentile |
| hidden | 20 | 0.036 | 50% (20) | 30% (20) | bca, percentile |
| near | 100 | 0.000 | 100% (100) | 100% (100) | percentile |
| proxy | 100 | 0.000 | 100% (100) | 100% (100) | percentile |
| several | 410 | 0.014 | 82% (410) | 73% (410) | percentile |
| smote | 50 | 0.004 | 86% (50) | 84% (50) | bca, percentile |
| temporal | 20 | 0.037 | 90% (20) | 90% (20) | percentile |

## Recovery, found and missed apart

A missed leak cannot be measured: its share of the inflation is reported as zero. The first row shows how well the tool measures the leaks it finds, the second what a miss costs, the third both together.

| Runs | Number | Median abs. error | Coverage | Coverage, one split |
| --- | --- | --- | --- | --- |
| Every planted leak detected | 770 | 0.002 | 96.2% | 89.2% |
| A planted leak missed | 110 | 0.019 | 42.7% | 44.5% |
| All runs with a planted leak | 880 | 0.003 | 89.5% | 83.6% |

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
| near_duplicates | bike | 10 | 98% | 0 |
| near_duplicates | appliances | 10 | 100% | 0 |
| near_duplicates | wine | 10 | 100% | 0 |
| near_duplicates | abalone | 10 | 83% | 0 |
| oversampling | breast_cancer | 20 | 77% | 32 |
| oversampling | digits | 18 | 98% | 1 |
| oversampling | synthetic | 20 | 99% | 124 |
| oversampling | har | 18 | 78% | 0 |
| oversampling | wine | 20 | 93% | 89 |

## The planted proxy: alone, with it, without it

Scenarios with the proxy as the only planted leak. Alone: the planted column scored on its own. With it: all features together. Without it: all the other features. Medians over runs, all measured as the proxy check measures (training rows, its folds).

| Dataset | Runs | Found | Alone | With it | Without it |
| --- | --- | --- | --- | --- | --- |
| breast_cancer | 10 | 100% (10) | 0.994 | 0.996 | 0.989 |
| digits | 10 | 100% (10) | 0.997 | 0.997 | 0.978 |
| diabetes | 10 | 100% (10) | 0.861 | 0.860 | 0.370 |
| synthetic | 10 | 100% (10) | 1.000 | 0.998 | 0.944 |
| parkinsons | 10 | 100% (10) | 0.767 | 0.734 | -0.868 |
| har | 10 | 100% (10) | 0.995 | 0.997 | 0.948 |
| bike | 20 | 100% (20) | 0.848 | 0.908 | 0.879 |
| appliances | 20 | 90% (20) | 0.735 | 0.771 | 0.008 |
| wine | 10 | 100% (10) | 1.000 | 0.998 | 0.763 |
| abalone | 10 | 100% (10) | 0.795 | 0.829 | 0.418 |

## Ranking: strong leak gets the larger share

- dup strong, proxy weak: correct ranking in 92% of 80 runs
- proxy strong, dup weak: correct ranking in 100% of 60 runs

## Interactions

- group_leakage|exact_duplicates: median +0.004, negative in 14% of 130 runs
- target_proxy|exact_duplicates: median +0.011, negative in 2% of 66 runs
- group_leakage|target_proxy: median +0.150, negative in 2% of 80 runs
- oversampling|near_duplicates: median +0.000, negative in 44% of 80 runs
- group_leakage|oversampling: median +0.004, negative in 14% of 44 runs
- group_leakage|near_duplicates: median +0.000, negative in 6% of 47 runs
- oversampling|exact_duplicates: median +0.001, negative in 7% of 44 runs
- exact_duplicates|near_duplicates: median +0.000, negative in 0% of 48 runs
- hidden_groups|target_proxy: median +1.433, negative in 0% of 10 runs
- temporal_leakage|exact_duplicates: median -0.011, negative in 67% of 21 runs
- temporal_leakage|target_proxy: median +0.179, negative in 11% of 18 runs

## Order dependence of one-at-a-time attribution

- Median largest change in a leak's credit across orders: 17% of the total inflation (90th percentile 100%, 410 runs with 2+ leaks)
- Shapley values add up to the inflation in every run (largest gap 4.4e-16)

## Interaction experiment: a natural leak kept, a second leak planted on top

| Dataset | Planted | Natural leak flagged | True interaction | Estimated | Error | Runs |
| --- | --- | --- | --- | --- | --- | --- |
| bike | dup:high | 100% | +0.087 | +0.038 | 0.020 | 10 |
| bike | temporal:high | 100% | +0.172 | +0.060 | 0.041 | 10 |
| parkinsons | dup:high | 100% | +0.477 | +0.477 | 0.000 | 10 |
| parkinsons | group:high | 100% | +0.975 | +1.361 | 0.492 | 10 |

Error: median absolute difference over seeds. A negative interaction means fixing either leak alone already removes part of what the other inflates.

## Inflation by scenario (mean over seeds)

| Dataset | Scenario | Inflation | True inflation | Corrected |
| --- | --- | --- | --- | --- |
| breast_cancer | clean | +0.000 | +0.000 | 0.994 |
| breast_cancer | dup:high | +0.002 | +0.002 | 0.994 |
| breast_cancer | near:high | +0.002 | +0.002 | 0.994 |
| breast_cancer | group:high | +0.008 | +0.009 | 0.992 |
| breast_cancer | proxy:high | +0.006 | +0.006 | 0.994 |
| breast_cancer | dup:high+group:high | +0.007 | +0.009 | 0.993 |
| breast_cancer | dup:high+proxy:low | +0.002 | +0.003 | 0.996 |
| breast_cancer | dup:low+proxy:high | +0.006 | +0.006 | 0.994 |
| breast_cancer | group:high+proxy:high | +0.008 | +0.009 | 0.992 |
| breast_cancer | smote:high | +0.003 | +0.003 | 0.995 |
| breast_cancer | dup:high+group:high+smote:high | +0.001 | +0.009 | 0.999 |
| digits | clean | +0.000 | +0.000 | 0.987 |
| digits | dup:high | +0.006 | +0.006 | 0.987 |
| digits | near:high | +0.006 | +0.006 | 0.987 |
| digits | group:high | +0.020 | +0.014 | 0.980 |
| digits | proxy:high | +0.013 | +0.013 | 0.987 |
| digits | dup:high+group:high | +0.009 | +0.014 | 0.991 |
| digits | dup:high+proxy:low | +0.007 | +0.005 | 0.984 |
| digits | dup:low+proxy:high | +0.013 | +0.013 | 0.987 |
| digits | group:high+proxy:high | +0.020 | +0.014 | 0.980 |
| digits | smote:high | +0.002 | +0.003 | 0.988 |
| digits | dup:high+group:high+smote:high | +0.007 | +0.014 | 0.993 |
| diabetes | clean | +0.000 | +0.000 | 0.391 |
| diabetes | dup:high | +0.153 | +0.153 | 0.391 |
| diabetes | near:high | +0.151 | +0.151 | 0.391 |
| diabetes | group:high | +0.598 | +0.555 | 0.349 |
| diabetes | proxy:high | +0.479 | +0.479 | 0.391 |
| diabetes | dup:high+group:high | +0.462 | +0.565 | 0.495 |
| diabetes | dup:high+proxy:low | +0.128 | +0.261 | 0.524 |
| diabetes | dup:low+proxy:high | +0.491 | +0.491 | 0.391 |
| diabetes | group:high+proxy:high | +0.585 | +0.542 | 0.349 |
| synthetic | clean | +0.000 | +0.000 | 0.946 |
| synthetic | dup:high | +0.022 | +0.022 | 0.946 |
| synthetic | near:high | +0.021 | +0.021 | 0.946 |
| synthetic | group:high | +0.055 | +0.053 | 0.945 |
| synthetic | proxy:high | +0.053 | +0.053 | 0.946 |
| synthetic | dup:high+group:high | +0.039 | +0.053 | 0.961 |
| synthetic | dup:high+proxy:low | +0.011 | +0.039 | 0.974 |
| synthetic | dup:low+proxy:high | +0.054 | +0.054 | 0.946 |
| synthetic | group:high+proxy:high | +0.055 | +0.053 | 0.945 |
| synthetic | smote:high | +0.041 | +0.048 | 0.954 |
| synthetic | dup:high+group:high+smote:high | +0.033 | +0.053 | 0.967 |
| parkinsons | clean | +0.000 | +0.000 | -0.541 |
| parkinsons | dup:high | +0.524 | +0.524 | -0.541 |
| parkinsons | near:high | +0.518 | +0.518 | -0.541 |
| parkinsons | group:high | +1.475 | +1.098 | -0.938 |
| parkinsons | hidden:high | +1.917 | +1.098 | -1.380 |
| parkinsons | proxy:high | +1.305 | +1.305 | -0.541 |
| parkinsons | dup:high+group:high | +0.944 | +1.222 | -0.283 |
| parkinsons | group:high+proxy:high | +1.794 | +1.416 | -0.938 |
| parkinsons | hidden:high+proxy:high | +2.235 | +1.416 | -1.380 |
| har | clean | +0.000 | +0.000 | 0.943 |
| har | dup:high | +0.024 | +0.024 | 0.943 |
| har | near:high | +0.021 | +0.021 | 0.943 |
| har | group:high | +0.021 | +0.020 | 0.956 |
| har | hidden:high | +0.000 | +0.020 | 0.978 |
| har | proxy:high | +0.051 | +0.051 | 0.943 |
| har | dup:high+group:high | +0.044 | +0.031 | 0.945 |
| har | group:high+proxy:high | +0.043 | +0.042 | 0.956 |
| har | hidden:high+proxy:high | +0.022 | +0.042 | 0.978 |
| har | smote:high | +0.002 | +0.004 | 0.945 |
| har | dup:high+group:high+smote:high | +0.029 | +0.032 | 0.961 |
| bike | clean | +0.000 | +0.000 | 0.724 |
| bike | dup:high | +0.089 | +0.089 | 0.724 |
| bike | near:high | +0.084 | +0.089 | 0.728 |
| bike | temporal:high | +0.152 | +0.173 | 0.745 |
| bike | proxy:high | +0.165 | +0.165 | 0.724 |
| bike | dup:high+temporal:high | +0.152 | +0.195 | 0.766 |
| bike | proxy:high+temporal:high | +0.170 | +0.191 | 0.745 |
| bike | dup:high+proxy:low | +0.074 | +0.098 | 0.748 |
| appliances | clean | +0.000 | +0.000 | -0.492 |
| appliances | dup:high | +0.632 | +0.632 | -0.492 |
| appliances | near:high | +0.616 | +0.616 | -0.492 |
| appliances | temporal:high | +0.480 | +0.579 | -0.394 |
| appliances | proxy:high | +1.306 | +1.306 | -0.492 |
| appliances | dup:high+temporal:high | +0.528 | +0.809 | -0.211 |
| appliances | proxy:high+temporal:high | +1.058 | +1.323 | -0.227 |
| appliances | dup:high+proxy:low | +0.397 | +0.960 | 0.070 |
| wine | clean | +0.000 | +0.000 | 0.779 |
| wine | dup:high | +0.086 | +0.086 | 0.779 |
| wine | near:high | +0.085 | +0.085 | 0.779 |
| wine | group:high | +0.221 | +0.239 | 0.778 |
| wine | proxy:high | +0.220 | +0.220 | 0.779 |
| wine | dup:high+group:high | +0.173 | +0.239 | 0.827 |
| wine | dup:high+proxy:low | +0.103 | +0.162 | 0.838 |
| wine | dup:low+proxy:high | +0.220 | +0.220 | 0.779 |
| wine | group:high+proxy:high | +0.222 | +0.239 | 0.778 |
| wine | smote:high | +0.150 | +0.162 | 0.790 |
| wine | dup:high+group:high+smote:high | +0.091 | +0.239 | 0.909 |
| abalone | clean | +0.002 | +0.000 | 0.437 |
| abalone | dup:high | +0.127 | +0.125 | 0.437 |
| abalone | near:high | +0.085 | +0.113 | 0.467 |
| abalone | group:high | +0.477 | +0.414 | 0.374 |
| abalone | proxy:high | +0.412 | +0.412 | 0.439 |
| abalone | dup:high+group:high | +0.421 | +0.439 | 0.455 |
| abalone | dup:high+proxy:low | +0.108 | +0.181 | 0.511 |
| abalone | dup:low+proxy:high | +0.419 | +0.419 | 0.439 |
| abalone | group:high+proxy:high | +0.553 | +0.490 | 0.374 |

## Proxy detection by noise level (noise in units of the target's standard deviation)

| Dataset | 0.2 | 0.3 | 0.4 | 0.6 | 0.8 | 1.0 | 1.5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| abalone | 100% | 100% | 100% | 40% | 0% | 0% | 0% |
| appliances | 100% | 100% | 100% | 100% | 90% | 60% | 0% |
| bike | 100% | 100% | 100% | 0% | 0% | 0% | 0% |
| breast_cancer | 100% | 100% | 100% | 100% | 60% | 10% | 0% |
| diabetes | 100% | 100% | 100% | 100% | 50% | 10% | 0% |
| digits | 100% | 100% | 100% | 100% | 90% | 0% | 0% |
| har | 100% | 100% | 100% | 100% | 90% | 10% | 0% |
| parkinsons | 100% | 100% | 100% | 60% | 20% | 10% | 0% |
| synthetic | 100% | 100% | 100% | 100% | 100% | 90% | 10% |
| wine | 100% | 100% | 100% | 100% | 100% | 100% | 50% |

Median run time 1.5 s, at most 4 model fits per audit.