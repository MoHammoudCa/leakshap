# The second run on outside code (6 December 2026)

The rules of this run are in `second_set_rules.md`, committed before the reader was changed. The run was made
once, with the changed reader committed (`8abb289`), and nothing in the reader or in the rules was changed
after the numbers were seen. Files: `second_run/`.

One notebook was left out under rule 7: `2021-09-29-nb_1147` shares three quarters of its lines with one of
the 38 test files. Its label is "no model", so only the false-alarm counts lose one notebook. 99 are counted.

## The result

13 of the 99 notebooks did not parse as one Python file after conversion: a syntax error in a single cell
is enough (5 "invalid syntax", 4 "unexpected indent", 4 others; all but one have a Python 3 kernel).
Every tool here was given the same converted file, so all of them count these 13 as nothing named. Yang et
al.'s own tool failed on 6.

Found level:

| | Preprocessing leaks named | False alarms | Overlap leaks named | False alarms | Multi-test leaks named | False alarms |
| --- | --- | --- | --- | --- | --- | --- |
| LeakDeflator, changed reader | 12 of 20 | 7 of 79 | 4 of 8 | 3 of 91 | 5 of 32 | 0 of 67 |
| LeakDeflator, reader of the first run | 12 of 20 | 7 of 79 | 4 of 8 | 3 of 91 | 5 of 32 | 0 of 67 |
| waldean | 13 of 20 | 3 of 79 | 4 of 8 | 12 of 91 | 0 of 32 | 0 of 67 |
| mlguard-lint | 11 of 20 | 5 of 79 | 3 of 8 | 16 of 91 | 0 of 32 | 0 of 67 |
| leaklens | 9 of 20 | 7 of 79 | 5 of 8 | 11 of 91 | 0 of 32 | 0 of 67 |
| Yang et al., their own published run | 15 of 20 | 0 of 79 | 7 of 8 | 0 of 91 | 18 of 32 | 1 of 67 |

With "possible" findings counted too, LeakDeflator names 11 of 32 multi-test leaks with 2 false alarms;
mlguard-lint names 17 with 11.

## What it shows

1. **The changes to the reader did not help on new notebooks.** They raised the 38 test files from 15 to
   24 of 27 preprocessing leaks and from 3 to 4 of 4 overlap leaks, which is a development result. On the 99
   fresh notebooks the two readers differ on one file, and no count moves. The habits that were fixed are
   real, but they are not what limits the reader on notebooks it has not seen.
2. **Among the tools that only read the syntax, LeakDeflator is in the middle on preprocessing leaks**:
   12 of 20, against 13 for waldean and 11 for mlguard-lint, with more false alarms than either (7 against 3
   and 5).
3. **On overlap leaks it has by far the fewest false alarms** for the same number of hits: 3 of 91, against
   10 to 16 for the other tools of its kind.
4. **It is the only one of those tools that names multi-test leaks at its strongest level**, and it does so
   with no false alarm, but it finds few of them: 5 of 32.
5. **Yang et al.'s data-flow analysis is clearly better than every tool that reads the syntax, ours
   included**: more leaks named on all three kinds and one false alarm in total. The paper cannot claim the
   script check matches it. What the script check adds lies elsewhere: sixteen kinds of leak instead of
   three, the join with what the data shows, and the measured effect on the score.
6. The sets are small. Twenty leaky notebooks cannot separate 12 hits from 13.

## Not looked at

The misses and false alarms of this run have not been read. Reading them to change the reader would turn
this set into development material too, and the first lesson above says that route gives less than it seems.
The two things this run points to without reading a notebook:

- 13 notebooks are lost to one cell that does not parse. A reader that skips such a cell and reads the
  rest would reach them (1 preprocessing, 1 overlap and 3 multi-test leaks are among them).
- The seven preprocessing false alarms are mostly S1 on its own. The open question from the first run, whether
  a step that learns only category names should be "found" or "possible", is the first place to look.
