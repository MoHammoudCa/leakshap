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
| breast_cancer | 0.996 | none | 0.000 (largest) |
| digits | 0.933 | none | 0.000 (largest) |
| diabetes | 0.462 | none | 0.000 (largest) |
| synthetic | 0.888 | none | 0.000 (largest) |
| parkinsons | -0.406 | none | 0.000 (largest) |
| har | 0.969 | none | 0.000 (largest) |
| bike | 0.269 | none | 0.000 (largest) |
| appliances | -0.387 | none | 0.000 (largest) |
| wine | 0.773 | near | 0.002 (largest) |
| abalone | 0.547 | none | 0.000 (largest) |

## Recovery of the true inflation

True inflation = leaky score minus the clean twin's score (the average of several leak-free splits for leaks fixed by a new split). Coverage: share of runs whose interval contains it.

| Planted | Runs | Median abs. error | Coverage | Coverage, one split | Interval |
| --- | --- | --- | --- | --- | --- |
| dup | 100 | 0.000 | 100% (100) | 100% (100) | percentile |
| group | 80 | 0.033 | 100% (80) | 91% (80) | percentile |
| hidden | 20 | 0.037 | 50% (20) | 50% (20) | bca, percentile |
| near | 100 | 0.000 | 100% (100) | 99% (100) | percentile |
| proxy | 100 | 0.000 | 98% (100) | 98% (100) | bca, percentile |
| several | 410 | 0.019 | 88% (410) | 82% (410) | percentile |
| smote | 50 | 0.002 | 80% (50) | 82% (50) | bca, percentile |
| temporal | 20 | 0.019 | 100% (20) | 100% (20) | percentile |

## Recovery, found and missed apart

A missed leak cannot be measured: its share of the inflation is reported as zero. The first row shows how well the tool measures the leaks it finds, the second what a miss costs, the third both together.

| Runs | Number | Median abs. error | Coverage | Coverage, one split |
| --- | --- | --- | --- | --- |
| Every planted leak detected | 762 | 0.002 | 99.5% | 95.3% |
| A planted leak missed | 118 | 0.028 | 41.5% | 42.4% |
| All runs with a planted leak | 880 | 0.004 | 91.7% | 88.2% |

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

- dup strong, proxy weak: correct ranking in 68% of 80 runs
- proxy strong, dup weak: correct ranking in 98% of 60 runs

## Interactions

- group_leakage|exact_duplicates: median -0.000, negative in 52% of 130 runs
- target_proxy|exact_duplicates: median +0.003, negative in 29% of 63 runs
- group_leakage|target_proxy: median +0.023, negative in 22% of 80 runs
- oversampling|near_duplicates: median -0.000, negative in 55% of 78 runs
- group_leakage|oversampling: median +0.003, negative in 21% of 42 runs
- group_leakage|near_duplicates: median +0.000, negative in 27% of 41 runs
- oversampling|exact_duplicates: median +0.000, negative in 19% of 42 runs
- exact_duplicates|near_duplicates: median +0.000, negative in 45% of 42 runs
- hidden_groups|target_proxy: median +0.283, negative in 17% of 12 runs
- hidden_groups|exact_duplicates: median -0.000, negative in 100% of 1 runs
- temporal_leakage|exact_duplicates: median +0.014, negative in 40% of 20 runs
- temporal_leakage|target_proxy: median +0.103, negative in 25% of 20 runs

## Order dependence of one-at-a-time attribution

- Median largest change in a leak's credit across orders: 12% of the total inflation (90th percentile 87%, 410 runs with 2+ leaks)
- Shapley values add up to the inflation in every run (largest gap 1.1e-16)

## Interaction experiment: a natural leak kept, a second leak planted on top

| Dataset | Planted | Natural leak flagged | True interaction | Estimated | Error | Runs |
| --- | --- | --- | --- | --- | --- | --- |
| bike | dup:high | 100% | +0.026 | +0.017 | 0.024 | 10 |
| bike | temporal:high | 100% | +0.064 | +0.053 | 0.068 | 10 |
| parkinsons | dup:high | 100% | +0.191 | +0.191 | 0.000 | 10 |
| parkinsons | group:high | 100% | +0.343 | +0.481 | 0.321 | 10 |

Error: median absolute difference over seeds. A negative interaction means fixing either leak alone already removes part of what the other inflates.

## Inflation by scenario (mean over seeds)

| Dataset | Scenario | Inflation | True inflation | Corrected |
| --- | --- | --- | --- | --- |
| breast_cancer | clean | +0.000 | +0.000 | 0.996 |
| breast_cancer | dup:high | +0.001 | +0.001 | 0.996 |
| breast_cancer | near:high | +0.001 | +0.001 | 0.996 |
| breast_cancer | group:high | +0.011 | +0.004 | 0.988 |
| breast_cancer | proxy:high | +0.004 | +0.004 | 0.996 |
| breast_cancer | dup:high+group:high | +0.003 | +0.004 | 0.996 |
| breast_cancer | dup:high+proxy:low | +0.000 | +0.001 | 0.997 |
| breast_cancer | dup:low+proxy:high | +0.004 | +0.004 | 0.996 |
| breast_cancer | group:high+proxy:high | +0.012 | +0.005 | 0.988 |
| breast_cancer | smote:high | +0.002 | +0.001 | 0.995 |
| breast_cancer | dup:high+group:high+smote:high | +0.004 | +0.005 | 0.995 |
| digits | clean | +0.000 | +0.000 | 0.933 |
| digits | dup:high | +0.014 | +0.014 | 0.933 |
| digits | near:high | +0.014 | +0.014 | 0.933 |
| digits | group:high | +0.051 | +0.033 | 0.918 |
| digits | proxy:high | +0.070 | +0.066 | 0.929 |
| digits | dup:high+group:high | +0.041 | +0.035 | 0.930 |
| digits | dup:high+proxy:low | +0.009 | +0.028 | 0.952 |
| digits | dup:low+proxy:high | +0.068 | +0.066 | 0.931 |
| digits | group:high+proxy:high | +0.082 | +0.064 | 0.918 |
| digits | smote:high | +0.003 | +0.003 | 0.933 |
| digits | dup:high+group:high+smote:high | +0.036 | +0.034 | 0.934 |
| diabetes | clean | +0.000 | +0.000 | 0.462 |
| diabetes | dup:high | +0.020 | +0.020 | 0.462 |
| diabetes | near:high | +0.020 | +0.020 | 0.462 |
| diabetes | group:high | +0.031 | +0.022 | 0.476 |
| diabetes | proxy:high | +0.405 | +0.405 | 0.462 |
| diabetes | dup:high+group:high | +0.036 | +0.029 | 0.478 |
| diabetes | dup:high+proxy:low | +0.017 | +0.106 | 0.551 |
| diabetes | dup:low+proxy:high | +0.406 | +0.406 | 0.462 |
| diabetes | group:high+proxy:high | +0.404 | +0.394 | 0.476 |
| synthetic | clean | +0.000 | +0.000 | 0.888 |
| synthetic | dup:high | +0.012 | +0.012 | 0.888 |
| synthetic | near:high | +0.011 | +0.011 | 0.888 |
| synthetic | group:high | +0.024 | +0.014 | 0.889 |
| synthetic | proxy:high | +0.112 | +0.112 | 0.888 |
| synthetic | dup:high+group:high | +0.021 | +0.015 | 0.892 |
| synthetic | dup:high+proxy:low | +0.003 | +0.074 | 0.959 |
| synthetic | dup:low+proxy:high | +0.112 | +0.112 | 0.888 |
| synthetic | group:high+proxy:high | +0.111 | +0.101 | 0.889 |
| synthetic | smote:high | +0.030 | +0.032 | 0.890 |
| synthetic | dup:high+group:high+smote:high | +0.016 | +0.017 | 0.900 |
| parkinsons | clean | +0.000 | +0.000 | -0.406 |
| parkinsons | dup:high | +0.211 | +0.211 | -0.406 |
| parkinsons | near:high | +0.211 | +0.211 | -0.406 |
| parkinsons | group:high | +0.548 | +0.553 | -0.590 |
| parkinsons | hidden:high | +0.420 | +0.553 | -0.462 |
| parkinsons | proxy:high | +1.242 | +1.242 | -0.406 |
| parkinsons | dup:high+group:high | +0.504 | +0.615 | -0.483 |
| parkinsons | group:high+proxy:high | +1.445 | +1.449 | -0.590 |
| parkinsons | hidden:high+proxy:high | +1.317 | +1.449 | -0.462 |
| har | clean | +0.000 | +0.000 | 0.969 |
| har | dup:high | +0.010 | +0.010 | 0.969 |
| har | near:high | +0.010 | +0.010 | 0.969 |
| har | group:high | +0.010 | +0.004 | 0.959 |
| har | hidden:high | +0.000 | +0.004 | 0.970 |
| har | proxy:high | +0.020 | +0.020 | 0.969 |
| har | dup:high+group:high | +0.012 | +0.015 | 0.969 |
| har | group:high+proxy:high | +0.036 | +0.029 | 0.959 |
| har | hidden:high+proxy:high | +0.025 | +0.029 | 0.970 |
| har | smote:high | +0.003 | +0.004 | 0.970 |
| har | dup:high+group:high+smote:high | +0.011 | +0.016 | 0.971 |
| bike | clean | +0.000 | +0.000 | 0.269 |
| bike | dup:high | +0.026 | +0.026 | 0.269 |
| bike | near:high | +0.025 | +0.026 | 0.270 |
| bike | temporal:high | +0.081 | +0.064 | 0.253 |
| bike | proxy:high | +0.591 | +0.591 | 0.269 |
| bike | dup:high+temporal:high | +0.108 | +0.077 | 0.238 |
| bike | proxy:high+temporal:high | +0.608 | +0.592 | 0.253 |
| bike | dup:high+proxy:low | +0.020 | +0.190 | 0.439 |
| appliances | clean | +0.000 | +0.000 | -0.387 |
| appliances | dup:high | +0.381 | +0.381 | -0.387 |
| appliances | near:high | +0.381 | +0.381 | -0.387 |
| appliances | temporal:high | +0.526 | +0.543 | -0.371 |
| appliances | proxy:high | +0.769 | +1.011 | -0.145 |
| appliances | dup:high+temporal:high | +0.281 | +0.579 | -0.090 |
| appliances | proxy:high+temporal:high | +1.220 | +1.236 | -0.371 |
| appliances | dup:high+proxy:low | +0.441 | +0.555 | -0.273 |
| wine | clean | -0.000 | +0.000 | 0.774 |
| wine | dup:high | +0.011 | +0.012 | 0.774 |
| wine | near:high | +0.012 | +0.012 | 0.774 |
| wine | group:high | +0.014 | +0.034 | 0.824 |
| wine | proxy:high | +0.227 | +0.227 | 0.773 |
| wine | dup:high+group:high | +0.028 | +0.035 | 0.811 |
| wine | dup:high+proxy:low | +0.056 | +0.145 | 0.863 |
| wine | dup:low+proxy:high | +0.227 | +0.227 | 0.773 |
| wine | group:high+proxy:high | +0.176 | +0.196 | 0.824 |
| wine | smote:high | +0.055 | +0.059 | 0.777 |
| wine | dup:high+group:high+smote:high | +0.007 | +0.035 | 0.832 |
| abalone | clean | +0.000 | +0.000 | 0.547 |
| abalone | dup:high | +0.002 | +0.002 | 0.547 |
| abalone | near:high | -0.001 | +0.002 | 0.550 |
| abalone | group:high | +0.068 | +0.024 | 0.479 |
| abalone | proxy:high | +0.324 | +0.324 | 0.547 |
| abalone | dup:high+group:high | +0.006 | +0.023 | 0.539 |
| abalone | dup:high+proxy:low | +0.010 | +0.065 | 0.603 |
| abalone | dup:low+proxy:high | +0.323 | +0.323 | 0.547 |
| abalone | group:high+proxy:high | +0.404 | +0.360 | 0.479 |

Median run time 1.1 s, at most 4 model fits per audit.