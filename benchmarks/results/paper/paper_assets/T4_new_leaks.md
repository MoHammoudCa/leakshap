| Leak | Strong: found | Weak: found | Missed but caught by another check | Control flagged | Control (harmless look-alike) |
|---|---|---|---|---|---|
| ID leakage | 67% (300) | 77% (100) | 80% (123) | 0% (100) | record numbers in random order |
| Missingness proxy | 90% (300) | 55% (100) | 0% (75) | 0% (100) | cells emptied at random |
| Target encoding | 100% (300) | 100% (100) | – | 5% (100) | an encoding computed from training rows only |

Judged on seeds 100 to 109, which none of the three checks' rules were set on (number of runs in brackets). Found: the planted column is flagged by its own check; caught by another check: a missed column is still flagged by a different column check, so it can still be dropped.
