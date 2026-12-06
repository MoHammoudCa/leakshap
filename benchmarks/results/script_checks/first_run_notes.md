# The first run on outside code (6 December 2026)

The rules of the script check were frozen at commit `5c80af3` before this run. The numbers in
`script_compare_summary.md` are that run, and nothing was changed after seeing them. They are the judged result.

The outside set is the 38 test files of Yang et al.'s tool (`tests/inputs`, commit `a7d038b`), with the leaks
their own tests expect: 32 files have a preprocessing label (27 leaky, 5 clean) and 6 have an overlap label
(4 leaky, 2 clean). Their tool is not in the table, because the labels are its own expected output.

## What it shows

| | Preprocessing leaks named | False alarms | Overlap leaks named | False alarms |
| --- | --- | --- | --- | --- |
| LeakDeflator | 15 of 27 | 1 of 5 | 3 of 4 | 0 of 2 |
| mlguard-lint | 17 of 27 | 1 of 5 | 3 of 4 | 0 of 2 |
| waldean | 17 of 27 | 1 of 5 | 1 of 4 | 0 of 2 |
| leaklens | 15 of 27 | 2 of 5 | 3 of 4 | 0 of 2 |

On our own 84 scripts and on the paper's 26, LeakDeflator names every leak and the next tool names about
40% and 70%. On real notebooks it is level with the best of the others, not ahead. No tool names more than
17 of the 27 preprocessing leaks.

The sets are small. A difference of two files is not evidence that one tool is better than another.

## Why 12 preprocessing leaks were missed

Each file was read after the run. The causes, with the files:

| Cause | Files |
| --- | --- |
| The whole table has a name that says "train" (`X_train_pos`, or the labelled part cut off a joined table by position), and is split afterwards. The reader believed the name. | `nb_334422`, and the overlap miss `yogmoh_news-category` |
| A statistic or a fitted step reaches a column through attribute access (`data.Tip_percent = data.Tip_percent.fillna(...mean())`) or through a function handed to `.apply` | `nb_481597`, `nb_362989` |
| Scaling written by hand: `(x - x.mean()) / x.std()` on all rows, then the split | `nb_1080148`, `nb_273933` |
| `fit` and `transform` on all rows on separate lines, the result passed through one more function before the split | `nb_205857` |
| A step fitted on the training rows, then a hand-written loop over folds of those rows (rule S3, but the folds come from an old-style `StratifiedKFold(y=...)` object) | `nb_471253` |
| Training and test files joined, statistics taken on the joined table, cut back by position; the script never scores anything, it only predicts | `titanic0` |
| Not covered by any rule: test rows filled with their own mean (`test1`); the target built from a mean over all rows (`nb_344814`); a split inside a class that receives already scaled training rows (`nb_424904`); the expected leak could not be located in the file (`nb_1090319`) | 4 files |

The first five causes are habits of real notebooks that the 84 development scripts do not have. They are
gaps in the reader, not in the rules.

## The false alarm

`nb_277256`: a `LabelEncoder` fitted on all rows before the split. The rule is right about the code, and
three other tools flag the same file. Yang et al. do not count it, because a label encoder learns only the
names of the categories. Whether S1 should say "found" or "possible" for encoders that learn names and
nothing else is open.

## What follows

Any change made to the reader because of these files turns them into development material, as happened
with the paper's 28 scripts (entry E3 of the plan). Numbers on Yang's files after such a change are
development results and must be reported as such. A new judgement then needs outside files that nobody on
the project has read.
