# LeakBench summary

190 audits over 4 datasets.

## Detection

| Leak | Detected when planted | Flagged when not planted |
| --- | --- | --- |
| exact_duplicates | 100% (95 runs) | 0% (95 runs) |
| group_leakage | 100% (75 runs) | 0% (115 runs) |
| target_proxy | 75% (80 runs) | 0% (110 runs) |
| oversampling | 93% (30 runs) | 0% (160 runs) |
| hidden_groups (never planted) | - | 0% (190 runs) |

Genuine features also flagged as possible proxies (left for the user to review, never dropped): breast_cancer 4.5, diabetes 0.0, digits 0.0, synthetic 0.0 per audit on average.

## Ranking: strong leak gets the larger share

- dup strong, proxy weak: correct ranking in 100% of 20 runs
- proxy strong, dup weak: correct ranking in 95% of 20 runs

## Interactions

- group_leakage|exact_duplicates: median -0.000, negative in 54% of 35 runs
- target_proxy|exact_duplicates: median +0.003, negative in 5% of 20 runs
- group_leakage|target_proxy: median +0.028, negative in 0% of 20 runs
- oversampling|near_duplicates: median -0.000, negative in 67% of 24 runs
- group_leakage|oversampling: median +0.003, negative in 7% of 14 runs
- group_leakage|near_duplicates: median +0.000, negative in 7% of 14 runs
- oversampling|exact_duplicates: median +0.000, negative in 43% of 14 runs
- exact_duplicates|near_duplicates: median +0.000, negative in 14% of 14 runs

## Order dependence of one-at-a-time attribution

- Median largest change in a leak's credit across orders: 6% of the total inflation (90th percentile 100%, 95 runs with 2+ leaks)
- Shapley values add up to the inflation in every run (largest gap 1.1e-16)

## Inflation by scenario (mean over seeds)

| Dataset | Scenario | Inflation | Corrected |
| --- | --- | --- | --- |
| breast_cancer | clean | +0.000 | 0.993 |
| breast_cancer | dup:high | +0.003 | 0.993 |
| breast_cancer | dup:high+group:high | +0.006 | 0.994 |
| breast_cancer | dup:high+group:high+smote:high | +0.005 | 0.995 |
| breast_cancer | dup:high+proxy:low | +0.003 | 0.990 |
| breast_cancer | dup:low+proxy:high | +0.007 | 0.992 |
| breast_cancer | group:high | +0.010 | 0.990 |
| breast_cancer | group:high+proxy:high | +0.010 | 0.990 |
| breast_cancer | proxy:high | +0.007 | 0.992 |
| breast_cancer | smote:high | +0.002 | 0.995 |
| diabetes | clean | +0.000 | 0.411 |
| diabetes | dup:high | +0.148 | 0.411 |
| diabetes | dup:high+group:high | +0.652 | 0.304 |
| diabetes | dup:high+proxy:low | +0.113 | 0.536 |
| diabetes | dup:low+proxy:high | +0.467 | 0.409 |
| diabetes | group:high | +0.629 | 0.315 |
| diabetes | group:high+proxy:high | +0.638 | 0.290 |
| diabetes | proxy:high | +0.459 | 0.409 |
| digits | clean | +0.000 | 0.987 |
| digits | dup:high | +0.006 | 0.987 |
| digits | dup:high+group:high | +0.020 | 0.980 |
| digits | dup:high+group:high+smote:high | +0.029 | 0.971 |
| digits | dup:high+proxy:low | +0.010 | 0.978 |
| digits | dup:low+proxy:high | +0.016 | 0.984 |
| digits | group:high | +0.022 | 0.978 |
| digits | group:high+proxy:high | +0.021 | 0.978 |
| digits | proxy:high | +0.016 | 0.984 |
| digits | smote:high | +0.000 | 0.992 |
| synthetic | clean | +0.000 | 0.948 |
| synthetic | dup:high | +0.018 | 0.948 |
| synthetic | dup:high+group:high | +0.036 | 0.964 |
| synthetic | dup:high+group:high+smote:high | +0.004 | 0.996 |
| synthetic | dup:high+proxy:low | +0.007 | 0.979 |
| synthetic | dup:low+proxy:high | +0.038 | 0.962 |
| synthetic | group:high | +0.058 | 0.942 |
| synthetic | group:high+proxy:high | +0.058 | 0.942 |
| synthetic | proxy:high | +0.038 | 0.962 |
| synthetic | smote:high | +0.012 | 0.984 |

## Proxy detection by noise level (noise in units of the target's standard deviation)

| Dataset | 0.2 | 0.3 | 0.4 | 0.6 | 0.8 | 1.0 | 1.5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| breast_cancer | 100% | 100% | 100% | 100% | 40% | 0% | 0% |
| diabetes | 100% | 100% | 100% | 0% | 0% | 0% | 0% |
| digits | 100% | 100% | 100% | 100% | 40% | 0% | 0% |
| synthetic | 100% | 100% | 100% | 100% | 100% | 60% | 0% |

Median run time 2.3 s, at most 4 model fits per audit.