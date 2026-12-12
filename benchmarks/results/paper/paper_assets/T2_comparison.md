| Planted leak | LeakDeflator | Deepchecks | Yang et al. | LeakageDetector | bioLeak | leakr | BORG |
|---|---|---|---|---|---|---|---|
| Exact copies | 100% (117) | 62% (117) | – | – | 100% (117) | 37% (117) | 56% (117) |
| Near copies | 100% (30) | 0% (30) | – | – | 100% (30) | 0% (30) | 0% (30) |
| Group leakage (column known) | 100% (87) | 0% (87) | – | – | 93% (87) | 0% (87) | 100% (87) |
| Hidden groups (no column) | 50% (12) | 0% (12) | – | – | 50% (12) | 0% (12) | 0% (12) |
| Temporal leakage | 100% (18) | 100% (18) | – | – | 0% (18) | 100% (18) | 100% (18) |
| Target proxy (lenient rule) | 81% (108) | 63% (108) | – | – | 81% (108) | 0% (108) | 0% (108) |
| Target proxy (strict rule) | 79% (108) | 42% (108) | – | – | 8% (108) | 0% (108) | 0% (108) |
| SMOTE before the split | 97% (30) | 0% (30) | – | – | 97% (30) | 0% (30) | 0% (30) |
| Nothing planted: false alarm | 20% (30) | 60% (30) | – | – | 60% (30) | 0% (30) | 0% (30) |
| Script: preprocessing or selection on all data | 100% (6) | 0% (6) | 100% (6) | 100% (6) | 0% (6) | 0% (6) | 0% (6) |
| Script: test set reused | 100% (3) | 0% (3) | 100% (3) | 100% (3) | 0% (3) | 0% (3) | 0% (3) |
| Script: oversampling before the split | 100% (2) | 0% (2) | 100% (2) | 100% (2) | 100% (2) | 0% (2) | 0% (2) |
| Script: split ignoring groups or time, copied rows | 100% (3) | 67% (3) | 0% (3) | 0% (3) | 67% (3) | 67% (3) | 100% (3) |
| Script, clean twin: any alarm | 57% (14) | 71% (14) | 0% (14) | 0% (14) | 64% (14) | 0% (14) | 0% (14) |

Share of cases where the tool reported the planted leak's kind (number of cases). A dash: the tool does not take that input. Target proxy, lenient rule: any flagged feature counts in a case with a planted proxy; strict rule: only the planted column itself counts (a dash where the tool's records do not name the flagged columns).
