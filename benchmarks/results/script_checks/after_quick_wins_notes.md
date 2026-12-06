# After the quick wins: a development result (6 December 2026)

The second run (`second_run_notes.md`) pointed to three things without a notebook being read. They were
changed, and the comparison was run again at commit `3854c42`. **These numbers are development results**: the
changes were chosen from the counts of this same set, so the set no longer judges the reader. Files:
`after_quick_wins/`.

## What was changed

1. **A notebook is read around a cell that is not Python.** 13 of 99 notebooks had been lost to one bad
   cell. Now 1 is (it is not a notebook at all). Every tool in the comparison gets the same converted file,
   so the other tools gain from this too.
2. **A step that learns only the names of categories** (`LabelEncoder`, `OrdinalEncoder`, `OneHotEncoder`,
   the label binarizers) fitted before the split is a possible leak, no longer a found one.
3. **Scoring the reader did not see.** Counted, not read: of the 19 multi-test notebooks the reader said
   nothing about, 13 showed it no score on test rows at all, and library names in them pointed to networks
   (5 with `validation_data=`, 3 with `.evaluate(`) and to accuracy worked out by hand (3). The reader now
   counts `model.evaluate()`, predictions compared with the true values, and test rows given to `fit` as
   `validation_data` (possible; found when callbacks can stop or keep a model on that score).

## The numbers

Found level, 99 notebooks:

| | Preprocessing leaks named | False alarms | Overlap leaks named | False alarms | Multi-test leaks named | False alarms |
| --- | --- | --- | --- | --- | --- | --- |
| LeakDeflator, second run (judged) | 12 of 20 | 7 of 79 | 4 of 8 | 3 of 91 | 5 of 32 | 0 of 67 |
| LeakDeflator, after the quick wins | 12 of 20 | 6 of 79 | 5 of 8 | 6 of 91 | 8 of 32 | 2 of 67 |
| waldean, on the same converted files | 14 of 20 | 4 of 79 | 5 of 8 | 13 of 91 | 0 of 32 | 0 of 67 |
| mlguard-lint, on the same converted files | 12 of 20 | 6 of 79 | 4 of 8 | 17 of 91 | 0 of 32 | 0 of 67 |
| Yang et al., their own published run | 15 of 20 | 0 of 79 | 7 of 8 | 0 of 91 | 18 of 32 | 1 of 67 |

With possible findings counted, LeakDeflator names 16 of 32 multi-test leaks (11 before) with 6 false alarms
(2 before); mlguard-lint names 19 with 11.

On the 38 test files: 24 of 27 preprocessing leaks and 4 of 4 overlap leaks as before, and the one false
alarm is gone (it was a `LabelEncoder`).

## Reading it

- Multi-test leaks named went from 5 to 8 at "found" and from 11 to 16 with "possible". That is the gain.
- Preprocessing leaks named did not move: 12 of 20. One false alarm fewer.
- Overlap: one more leak named and three more false alarms. All six overlap false alarms are S9, a model
  scored only on rows it was trained on. Yang et al. do not label that as an overlap leak when the notebook
  has no test set at all, so part of this is the mapping of S9 onto their "overlap", fixed before the second
  run and left as it was.
- Yang et al.'s analysis is still ahead on every kind.
