# Script checks next to the other script tools

Found: the tool's own strongest level. Any: found or possible (see `compare/script_tools.py`).
A finding counts for every rule it could reasonably mean. Findings that are not about leakage are left out.

Tools: mlguard-lint 0.1.1, waldean 0.6.0, leaklens 1.3.0, demyst 0.1.0a2, reproguard 0.5.2, ml-code-smell-detector 0.1.2.

## The 84 development scripts

LeakDeflator's rules were written against these scripts, so its own row shows coverage, not accuracy.

| Tool | Leaky, named (found) | Leaky, named (any) | Clean, flagged (found) | Clean, flagged (any) | Failed |
| --- | --- | --- | --- | --- | --- |
| leakdeflator | 48 of 48 | 51 of 52 | 0 of 32 | 29 of 32 | 0 |
| mlguard-lint | 20 of 48 | 28 of 52 | 1 of 32 | 23 of 32 | 0 |
| waldean | 12 of 48 | 12 of 52 | 1 of 32 | 1 of 32 | 0 |
| leaklens | 11 of 48 | 11 of 52 | 1 of 32 | 1 of 32 | 0 |
| demyst | 7 of 48 | 17 of 52 | 3 of 32 | 21 of 32 | 0 |
| reproguard | 5 of 48 | 5 of 52 | 1 of 32 | 1 of 32 | 0 |
| ml-code-smell-detector | 0 of 48 | 8 of 52 | 0 of 32 | 5 of 32 | 0 |

Leaky scripts named, by rule (found or possible):

| Rule | leakdeflator | mlguard-lint | waldean | leaklens | demyst | reproguard | ml-code-smell-detector |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S1 | 7/7 | 5/7 | 4/7 | 5/7 | 7/7 | 5/7 | 6/7 |
| S2 | 4/4 | 3/4 | 3/4 | 3/4 | 1/4 | 0/4 | 2/4 |
| S3 | 3/3 | 2/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 |
| S4 | 3/3 | 3/3 | 0/3 | 2/3 | 0/3 | 0/3 | 0/3 |
| S5 | 2/2 | 2/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| S6 | 5/5 | 1/5 | 3/5 | 0/5 | 5/5 | 0/5 | 0/5 |
| S7 | 3/3 | 2/3 | 1/3 | 1/3 | 3/3 | 0/3 | 0/3 |
| S8 | 4/4 | 3/4 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 |
| S9 | 4/4 | 0/4 | 0/4 | 0/4 | 1/4 | 0/4 | 0/4 |
| S10 | 2/2 | 1/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| S11 | 4/4 | 1/4 | 1/4 | 0/4 | 0/4 | 0/4 | 0/4 |
| S12 | 1/1 | 1/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| S13 | 2/2 | 2/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| S14 | 2/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| S15 | 1/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| S16 | 4/4 | 2/4 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 |

## The scripts of the paper's comparison

Written for Yang et al. and LeakageDetector, before the script check existed. The group and time splits cannot be settled from code, so they count under "any".

| Tool | Leaky, named (found) | Leaky, named (any) | Clean, flagged (found) | Clean, flagged (any) | Failed |
| --- | --- | --- | --- | --- | --- |
| leakdeflator | 11 of 11 | 13 of 13 | 0 of 13 | 0 of 13 | 0 |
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
| leakdeflator | 15 of 27 | 1 of 5 | 3 of 4 | 0 of 2 | 0 |
| mlguard-lint | 17 of 27 | 1 of 5 | 3 of 4 | 0 of 2 | 0 |
| waldean | 17 of 27 | 1 of 5 | 1 of 4 | 0 of 2 | 0 |
| leaklens | 15 of 27 | 2 of 5 | 3 of 4 | 0 of 2 | 0 |
| demyst | 14 of 27 | 1 of 5 | 1 of 4 | 0 of 2 | 0 |
| reproguard | 10 of 27 | 1 of 5 | 1 of 4 | 1 of 2 | 0 |
| ml-code-smell-detector | 1 of 27 | 0 of 5 | 0 of 4 | 1 of 2 | 0 |

