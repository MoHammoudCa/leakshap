# Script checks next to the other script tools

Found: the tool's own strongest level. Any: found or possible (see `compare/script_tools.py`).
A finding counts for every rule it could reasonably mean. Findings that are not about leakage are left out.

Tools: mlguard-lint 0.1.1, waldean 0.6.0, leaklens 1.3.0, demyst 0.1.0a2, reproguard 0.5.2, ml-code-smell-detector 0.1.2.

## The development scripts

LeakDeflator's rules were written against these scripts, so its own row shows coverage, not accuracy.

| Tool | Leaky, named (found) | Leaky, named (any) | Clean, flagged (found) | Clean, flagged (any) | Failed |
| --- | --- | --- | --- | --- | --- |
| leakdeflator | 58 of 58 | 61 of 62 | 0 of 34 | 31 of 34 | 0 |
| leakdeflator-first-run | 49 of 58 | 52 of 62 | 0 of 34 | 31 of 34 | 0 |
| mlguard-lint | 24 of 58 | 32 of 62 | 3 of 34 | 25 of 34 | 0 |
| waldean | 18 of 58 | 18 of 62 | 2 of 34 | 2 of 34 | 0 |
| leaklens | 15 of 58 | 15 of 62 | 1 of 34 | 1 of 34 | 0 |
| demyst | 9 of 58 | 26 of 62 | 3 of 34 | 23 of 34 | 0 |
| reproguard | 9 of 58 | 9 of 62 | 1 of 34 | 1 of 34 | 0 |
| ml-code-smell-detector | 0 of 58 | 12 of 62 | 0 of 34 | 6 of 34 | 0 |

Leaky scripts named, by rule (found or possible):

| Rule | leakdeflator | leakdeflator-first-run | mlguard-lint | waldean | leaklens | demyst | reproguard | ml-code-smell-detector |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S1 | 12/12 | 8/12 | 9/12 | 7/12 | 9/12 | 12/12 | 9/12 | 10/12 |
| S2 | 4/4 | 4/4 | 3/4 | 3/4 | 3/4 | 1/4 | 0/4 | 2/4 |
| S3 | 4/4 | 3/4 | 2/4 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 |
| S4 | 3/3 | 3/3 | 3/3 | 0/3 | 2/3 | 0/3 | 0/3 | 0/3 |
| S5 | 2/2 | 2/2 | 2/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| S6 | 9/9 | 5/9 | 1/9 | 6/9 | 0/9 | 9/9 | 0/9 | 0/9 |
| S7 | 3/3 | 3/3 | 2/3 | 1/3 | 1/3 | 3/3 | 0/3 | 0/3 |
| S8 | 4/4 | 4/4 | 3/4 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 |
| S9 | 4/4 | 4/4 | 0/4 | 0/4 | 0/4 | 1/4 | 0/4 | 0/4 |
| S10 | 2/2 | 2/2 | 1/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| S11 | 4/4 | 4/4 | 1/4 | 1/4 | 0/4 | 0/4 | 0/4 | 0/4 |
| S12 | 1/1 | 1/1 | 1/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| S13 | 2/2 | 2/2 | 2/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| S14 | 2/2 | 2/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| S15 | 1/2 | 1/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| S16 | 4/4 | 4/4 | 2/4 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 |

## The scripts of the paper's comparison

Written for Yang et al. and LeakageDetector, before the script check existed. The group and time splits cannot be settled from code, so they count under "any".

| Tool | Leaky, named (found) | Leaky, named (any) | Clean, flagged (found) | Clean, flagged (any) | Failed |
| --- | --- | --- | --- | --- | --- |
| leakdeflator | 11 of 11 | 13 of 13 | 0 of 13 | 0 of 13 | 0 |
| leakdeflator-first-run | 11 of 11 | 13 of 13 | 0 of 13 | 0 of 13 | 0 |
| mlguard-lint | 8 of 11 | 8 of 13 | 0 of 13 | 0 of 13 | 0 |
| waldean | 6 of 11 | 6 of 13 | 0 of 13 | 0 of 13 | 0 |
| leaklens | 8 of 11 | 8 of 13 | 0 of 13 | 0 of 13 | 0 |
| demyst | 3 of 11 | 3 of 13 | 0 of 13 | 12 of 13 | 0 |
| reproguard | 3 of 11 | 3 of 13 | 0 of 13 | 0 of 13 | 0 |
| ml-code-smell-detector | 0 of 11 | 6 of 13 | 0 of 13 | 6 of 13 | 0 |

## Yang et al.'s test files

Real notebooks from their repository, with the leaks their own tests expect. Nothing of LeakDeflator was written on them. Hit: a leak they expect is named. False alarm: a leak is named where they expect none. Found level only.

| Tool | Preprocessing: hits | Preprocessing: false alarms | Overlap: hits | Overlap: false alarms | Failed |
| --- | --- | --- | --- | --- | --- |
| leakdeflator | 24 of 27 | 1 of 5 | 4 of 4 | 0 of 2 | 0 |
| leakdeflator-first-run | 15 of 27 | 1 of 5 | 3 of 4 | 0 of 2 | 0 |
| mlguard-lint | 17 of 27 | 1 of 5 | 3 of 4 | 0 of 2 | 0 |
| waldean | 17 of 27 | 1 of 5 | 1 of 4 | 0 of 2 | 0 |
| leaklens | 15 of 27 | 2 of 5 | 3 of 4 | 0 of 2 | 0 |
| demyst | 14 of 27 | 1 of 5 | 1 of 4 | 0 of 2 | 0 |
| reproguard | 10 of 27 | 1 of 5 | 1 of 4 | 1 of 2 | 0 |
| ml-code-smell-detector | 1 of 27 | 0 of 5 | 0 of 4 | 1 of 2 | 0 |

## The notebooks Yang et al. labelled by hand

The second outside set, fixed before the reader was changed. Hit: a labelled leak is named. False alarm: a leak is named where the label says none. 13 notebooks did not parse as Python after conversion and count as nothing named for every tool.

Found level:

| Tool | Preprocessing: hits | false alarms | Overlap: hits | false alarms | Multi-test: hits | false alarms | Failed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| leakdeflator | 12 of 20 | 7 of 79 | 4 of 8 | 3 of 91 | 5 of 32 | 0 of 67 | 13 |
| leakdeflator-first-run | 12 of 20 | 7 of 79 | 4 of 8 | 3 of 91 | 5 of 32 | 0 of 67 | 13 |
| mlguard-lint | 11 of 20 | 5 of 79 | 3 of 8 | 16 of 91 | 0 of 32 | 0 of 67 | 13 |
| waldean | 13 of 20 | 3 of 79 | 4 of 8 | 12 of 91 | 0 of 32 | 0 of 67 | 13 |
| leaklens | 9 of 20 | 7 of 79 | 5 of 8 | 11 of 91 | 0 of 32 | 0 of 67 | 13 |
| demyst | 7 of 20 | 4 of 79 | 3 of 8 | 14 of 91 | 0 of 32 | 0 of 67 | 13 |
| reproguard | 9 of 20 | 5 of 79 | 4 of 8 | 11 of 91 | 0 of 32 | 0 of 67 | 13 |
| ml-code-smell-detector | 4 of 20 | 8 of 79 | 2 of 8 | 10 of 91 | 0 of 32 | 0 of 67 | 13 |
| Yang et al. (their own run) | 15 of 20 | 0 of 79 | 7 of 8 | 0 of 91 | 18 of 32 | 1 of 67 | 6 |

Found or possible:

| Tool | Preprocessing: hits | false alarms | Overlap: hits | false alarms | Multi-test: hits | false alarms | Failed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| leakdeflator | 12 of 20 | 7 of 79 | 4 of 8 | 3 of 91 | 11 of 32 | 2 of 67 | 13 |
| leakdeflator-first-run | 12 of 20 | 7 of 79 | 4 of 8 | 3 of 91 | 11 of 32 | 2 of 67 | 13 |
| mlguard-lint | 11 of 20 | 5 of 79 | 3 of 8 | 16 of 91 | 17 of 32 | 11 of 67 | 13 |
| waldean | 13 of 20 | 4 of 79 | 4 of 8 | 13 of 91 | 0 of 32 | 0 of 67 | 13 |
| leaklens | 9 of 20 | 7 of 79 | 5 of 8 | 11 of 91 | 0 of 32 | 0 of 67 | 13 |
| demyst | 14 of 20 | 24 of 79 | 3 of 8 | 14 of 91 | 0 of 32 | 0 of 67 | 13 |
| reproguard | 9 of 20 | 5 of 79 | 4 of 8 | 11 of 91 | 0 of 32 | 0 of 67 | 13 |
| ml-code-smell-detector | 15 of 20 | 18 of 79 | 5 of 8 | 28 of 91 | 0 of 32 | 0 of 67 | 13 |
| Yang et al. (their own run) | 15 of 20 | 0 of 79 | 7 of 8 | 0 of 91 | 18 of 32 | 1 of 67 | 6 |

