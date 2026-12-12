Detection

| Leak | Detected when planted | Flagged when not planted |
|---|---|---|
| Exact duplicates | 100% (390) | 0% (590) |
| Near duplicates | 100% (100) | 9% (880) |
| Group leakage | 100% (290) | 0% (690) |
| Hidden groups | 50% (40) | 0% (940) |
| Temporal leakage | 100% (60) | 0% (920) |
| Target proxy | 78% (360) | 0% (620) |
| Oversampling before the split | 81% (100) | 0% (880) |

Recovery of the true inflation

| Runs | Number | Median absolute error | Coverage (pooled interval) | Coverage (one split) |
|---|---|---|---|---|
| Every planted leak detected | 762 | 0.002 | 97.2% | 91.6% |
| A planted leak missed | 118 | 0.025 | 39.0% | 41.5% |
| All runs with a planted leak | 880 | 0.004 | 89.4% | 84.9% |

980 audits on 10 datasets (the 60 audits of the natural-leak experiment are reported separately in leakbench_summary.md). True inflation = leaky score minus the clean twin's score. Coverage: share of runs whose 95% interval contains the true inflation. A missed leak cannot be measured, so the runs with a missed leak lower the overall coverage.
