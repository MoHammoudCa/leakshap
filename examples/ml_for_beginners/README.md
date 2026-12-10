# Case study 2: a reviewer checks a published tutorial (ML-For-Beginners, cuisines)

**Source:** Microsoft, *ML-For-Beginners*, unit `4-Classification`, lessons 1 and 2,
[github.com/microsoft/ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners) at commit `8e5c0df`
(6 November 2026). MIT licence: see [data/LICENSE-ML-For-Beginners.txt](data/LICENSE-ML-For-Beginners.txt).

**The leak.** Lesson 1 balances the five cuisines with SMOTE on the whole table, before any split, and saves
the result as `cleaned_cuisines.csv`. Lesson 2 then splits that file 70/30 and reports an accuracy "over 80%"
(0.80). Synthetic recipes made from training recipes can land in the test set, which is the oversampling leak
LeakDeflator looks for.

**The data.** [data/cleaned_cuisines.csv](data/cleaned_cuisines.csv) is the published file, unchanged
(SHA-256 `2b2e5d0be3c61106f61cd5c232672d6364fb4dbdcc35f5d626c600ad44b32ea4`): 3,995 recipes, 799 per cuisine,
380 ingredient columns of 0 and 1. The lesson also publishes the table from before SMOTE, so the truth is known:
the first 2,448 rows are the real recipes, in their original order, and rows 2,448 to 3,994 are the 1,547
synthetic ones.

## Run it

```bash
python run_review.py        # about 30 seconds
```

1. `make_files.py` plays the author. It repeats lesson 2 (split seed 0, the lesson's one-vs-rest logistic
   regression) and saves what an author would share in `output/shared/`: `data.csv`, `split.csv` and
   `predictions.csv`.
2. `run_review.py` plays the reviewer. It checks the reported 0.80 with reviewer mode and writes the report
   to `output/review/`.

The same check works in the desktop window: click *I am reviewing someone else's result*, enter 0.80 and
`accuracy`, and pick the three files in `output/shared/` (the predictions under *Add predictions or the
script*, target `cuisine`, and `row_id` as the row ID column under *Advanced options*).

The rules of this case (seed, model, what counts as "reproduced") were fixed before it was first run, and
nothing was tuned on it.

## What LeakDeflator reports

| | Result |
| --- | --- |
| Reported accuracy (lesson) | 0.80 |
| Reproduced from the shared predictions | 0.819 (95% interval 0.797 to 0.841): **consistent** |
| Leaks found | 303 test rows are exact copies of training rows |
| Oversampling check | could not run: the table has no informative numeric columns, only 0/1 columns |
| Corrected accuracy | 0.824 |
| Inflation | −0.005 (95% interval −0.018 to +0.007): no measurable inflation |

## Checked against the truth

| | Result |
| --- | --- |
| Synthetic rows in the test set | 480 of 1,199 |
| Synthetic test rows removed (as exact copies) | 256 of 480 |
| Real test rows removed (real recipes that appear twice in the original data) | 47 of 719 |
| Accuracy of the shared predictions on the real test rows only | 0.819 |
| True inflation (all test rows minus real ones) | 0.000 |

**What this shows.**
- **The verdict is right.** The reported accuracy is consistent with the shared predictions, and for this
  model the leak did not inflate it: the accuracy on the real recipes alone is the same, and LeakDeflator's
  interval contains that truth.
- **The detection is incomplete.** SMOTE made these synthetic rows from 0/1 columns and stored them as
  whole numbers, so they are copies or partial copies of real recipes. LeakDeflator removed the 256 that are
  exact copies, but its oversampling check, built for numeric features, could not assess this table. Reading
  oversampling in binary data is on the list of planned detection improvements.
