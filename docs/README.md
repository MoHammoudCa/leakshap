# LeakDeflator user guide

This guide is for people who want to check a machine-learning result for data leakage without writing code.
Everything here is done in LeakDeflator's desktop window. If you use Python, the main
[README](../README.md) shows the same steps as code.

## What LeakDeflator does

A model is tested on data it has not seen during training. **Data leakage** is when information from the test
data slips into training anyway: the same patient on both sides, a copied row, a column that gives away the
answer. The model then looks better than it is.

Think of a teacher who accidentally uses some exam questions as homework. The class scores well, but part of
that score is memory, not skill. LeakDeflator finds the reused questions, takes them out, marks the exam again,
and tells you how many points each kind of reuse was worth.

In practice it:

1. **finds** the leaks in your data and your train/test split;
2. **fixes** them one combination at a time and scores the model again;
3. **splits** the drop in the score between the leaks (with Shapley values, a fair way of sharing credit),
   each with a 95% interval that shows how sure the number is.

LeakDeflator runs on your computer and does not send your data anywhere.

## Install it

You need Python 3.10 or newer.

1. **Windows and macOS:** install Python from [python.org](https://www.python.org/downloads/). On Windows,
   tick **"Add python.exe to PATH"** in the installer. **Linux:** install Python and Tk with your package
   manager (for example `sudo apt install python3 python3-tk`).
2. Open a terminal (Windows: *Command Prompt*; macOS: *Terminal*) and type one line:

   ```
   pip install "leakdeflator[gui]"
   ```

   Until the first release is on PyPI, install it from the repository instead:
   `pip install "leakdeflator[gui] @ git+https://github.com/leakdeflator/leakdeflator.git"`.

## Open the window

In the terminal, type `leakdeflator-gui` and press Enter. The window takes you through three steps, listed down
its left side: **Set up**, **What we find** and **The answer**. A finished step gets a tick, and a click on it
takes you back. Long steps run in the background, show their progress at the bottom, and can be stopped with
**Cancel**.

## Prepare your files

| File | What it holds | Needed? |
| --- | --- | --- |
| Data file | One row per example, one column per feature, plus the column the model predicts (the *target*). CSV, Excel or Parquet. | Yes |
| Split | Which rows were used for training and which for testing: either a column in the data file, or a separate file with two columns, `row_id` and `split` (values `train` and `test`). | Yes |
| Predictions file | The model's predictions for the test rows: `row_id`, `prediction`, and for classification optionally `score` (a probability). | No |

`row_id` is the row's number in the data file, starting at 0, or the value of a row-ID column you choose.

## Audit your own work

![The set-up step, auditing your own work on the Parkinson's example](images/gui_inputs_own_work.png)

The first step asks three questions. Each number turns into a tick once it is answered. The panel on the
right says who is being audited, what the scores will describe, and which answers are still missing.

If an answer is missing or does not fit (no data file, the same column chosen twice, a word where a number
belongs), the reason is written in red under the question it concerns, and the line at the bottom points to
it. The note goes away once you change an answer.

1. **Where is your data?** Click **Choose file** and pick your data. The columns are read in a moment.
2. **How was it split into training and test rows?** Choose **In a column of the data** and pick the column, or
   **In a separate file** and pick the file.
3. **Which column does the model predict?** Choose it under *The model predicts*. If your rows belong to people,
   patients, users or machines, choose that column under *Rows belong to*; **Suggest it for me** proposes
   candidates. Without it, LeakDeflator searches for a hidden one itself.
4. If you have the model's predictions or the script that made the result, click **Add predictions or the
   script**. A time column, a row-ID column and the settings of the analysis are under **Advanced options**;
   leave them as they are unless you have a reason to change them. When the data has a column named `row_id`,
   it is chosen as the row-ID column by itself, so a split or predictions file is matched on it.
5. Click **Look for leaks**. A path typed or pasted into the data box is read when you leave the box, or at the
   latest when you click. The checks report their progress at the bottom, and **Cancel** stops them.

If you change an answer after the checks have run, their findings and any answer measured from them are
cleared, and **Look for leaks** runs them again on the new answers. Changing only a setting of the measurement
(under **Advanced options**) clears the answer and keeps the findings. The mouse wheel scrolls the page; it never
changes the value of a drop-down or a number box.

![The second step: group leakage and a target proxy found](images/gui_findings.png)

**What we find** has one panel for each leak that was found (tagged **Found**), with a sentence on what was
seen and how many test rows or features it concerns. Columns that only you can judge are tagged **Check** and
are counted apart in the title, for example "We found 1 leak and 1 column to check": a strong, honest feature
looks the same as a leak until you say which it is. The checks that found nothing are named in one line under the panels;
**What each check said** opens their messages. Nothing has been measured at this point.

Some leaks flag columns that only you can judge: a **target proxy** predicts the target almost on its own, a
record number should say nothing about the target, and a column's empty cells can give the answer away.
LeakDeflator never removes such a column by itself. Each one has a tick box under **Your call**, inside the
panel of the leak that flagged it. A tick always means *leave this column out*. **Tick a flagged column only if
it would not be available, or would not look the same, when the model is used.** The panel on the right says
how many leaks will be fixed with your ticks, and which checks are waiting for your call. Then click **Measure
the inflation**.

If you added a script, what was read in it has a panel of its own: those findings are reported and, where
possible, measured apart; they are not among the fixes.

![The third step: the inflation, the three scores and each leak's share](images/gui_results.png)

**The answer** opens with the score once the leaks are fixed, for example "With the leaks fixed, the score
drops to 0.81", and says under it how much better the leaks made the score look. When the fixed model does no
better than one that learned nothing, the title says so in words. [Read the results](#read-the-results)
explains each number on it.

## Review someone else's files

Use this when you are checking a score that someone else reported, for example as a reviewer of a paper.

![The set-up step in a review, with the reported score and its metric](images/gui_inputs_review.png)

1. Click **I am reviewing someone else's result**.
2. Type the **Reported score** as it is written (for example `0.97` or `97%`) and choose its **Reported metric**
   (for example `accuracy`, `roc_auc` or `r2`).
3. Answer the three questions with the files they shared, as above. If they shared their **predictions**, add
   them with **Add predictions or the script**: LeakDeflator then checks their own model's predictions without
   retraining anything.
4. Click **Look for leaks**, make your call on any flagged column, and click **Measure the inflation**.

**The answer** then opens with a verdict in a coloured box:

- **consistent** (green): the reported number fits the score the shared files give;
- **could not be reproduced** (red): it does not, and everything below is about the files you were given,
  not about the paper's number.

When you have their predictions, nothing is retrained, so leaving a column out cannot be tried on their model.
A column you tick is then checked with a stand-in model, and the result has a panel of its own, outside the
shares.

What the corrected score describes depends on what you have:

| You have | The corrected score is |
| --- | --- |
| Their predictions | their predictions, scored only on the test rows that survive the fixes |
| No predictions | a stand-in model trained on their split and then on the corrected split; it is not their model |

[Case study 2](../examples/ml_for_beginners/README.md) shows a full review of a published tutorial.

## Read the results

| On the page | What it means |
| --- | --- |
| Looked like | the score with the leaks still in |
| With the leaks fixed | the score after every fix |
| Difference | the inflation: how much the leaks added. Near 0 means the leaks did not change the score. |
| The range under a number | its 95% interval: where the number would likely fall if the data were drawn again. An interval that includes 0 means the inflation may be zero. |
| The bar of a leak | its part of the inflation (its Shapley share); the shares add up to the inflation. The longest bar is the leak that matters most. |
| Fixed on its own | the change when only this leak is fixed |
| Added when the others are already fixed | the change this fix still makes after every other leak is fixed |
| How the leaks combine | the interaction of two leaks. A large value means they hide or strengthen each other, so fixing one alone tells you little. When it is large, a sentence above the bars says so. |
| A bar to the left of a centre line | a fix that raised the score: that leak made the model look worse, not better |
| Details (folded) | what the scores describe in the paper's terms (the estimand), the metric, how the intervals were made, and the no-skill score: what a model that learned nothing would score |

When a number rests on fewer than 10 independent units (for example 9 patients), its interval is less exact.
That warning, and the one for a fixed model that does no better than one with no skill, sit in an amber box
right under the three numbers, because they change what the numbers mean. Anything else to keep in mind is in
the panel **Before you quote these numbers**.

**Check the preprocessing** estimates how much scaling or feature selection fitted on all the data could have
added. Such steps happen in code and leave no trace in the files, so this is a separate estimate with a panel
of its own, not part of the shares. It needs LeakDeflator's own model, so the button is off when predictions
are scored; the line under it says so.

**Copy the summary** puts the result on the clipboard as plain text; **Show the summary as plain text** shows
the same text on the page. It opens with the title of the page and uses the same names ("Group leakage",
"R²"). After an export, **Open the report's folder** shows where the zip was saved. **Start another audit**
clears the window after asking. Closing the window while a step is running asks first.

**Keys.** Ctrl+Enter (Cmd+Enter on macOS) presses the step's main button, Escape cancels what is running, and
Ctrl+1, 2 or 3 opens a step that is open to you. Tab moves between the fields and buttons; Space or Enter
presses a button or ticks a box.

**Text size.** On Windows the window follows the display scaling (for example 150%). To set the size by hand on
any computer, start it with the environment variable `LEAKDEFLATOR_UI_SCALE`, for example `1.25`.

**Screen readers.** The window draws its own buttons, tick boxes and bars, and a screen reader cannot read
them. Everything the window shows is also in `report.html` of an export and in the output of the
`leakdeflator` command, which a screen reader can read.

## Save the results

**Export the report** saves one zip file. Unzip it and open `report.html` first: it gives the answer in a
sentence, explains each leak that was found in plain words, shows what each one cost, and says what to report.
Everything else is in the zip's `files` folder:

| File | Use |
| --- | --- |
| `cleaned_data.csv` | your data without the rows the fixes removed |
| `fixed_split.csv` | a leak-free train/test split |
| `removed_rows.csv` | each removed row and the reason |
| `safe_pipeline.py`, `model_info_sheet.md` | a starting point for a leak-free pipeline, and a checklist for reporting it |
| `reproduce.py` | re-runs the audit |
| `report.json` | every number of the audit |
| `reviewer_report.md`, `reviewer_report.html` | in a review: a one-page report to attach to your review |
| `environment.txt` | the software versions used |

From Python, `audit.export("out/")` writes the same files into a folder, with `report.html` next to them, and
`audit.export("audit.zip")` writes the zip. On the command line, `--out` takes either.

Tick **Include the input files** to put a copy of the inputs in the zip, so `reproduce.py` runs from the zip alone. Without them, the scripts point at the input files where they are on your computer.

## What each leak means

| Leak | In plain words | What you need to give |
| --- | --- | --- |
| Exact duplicates | the same row is in training and in testing | nothing |
| Near duplicates | a test row is an almost exact copy of a training row | nothing |
| Group leakage | the same person or object is in training and in testing | the group column |
| Hidden groups | an unmarked ID (such as age plus sex) links rows of the same person | nothing; it is searched for |
| Temporal leakage | the model is tested on data older than some of its training data | the time column |
| Target proxy | a column gives away the answer | your decision on each flagged column |
| Oversampling before the split | synthetic rows (SMOTE) made from test rows are in training, or the reverse | nothing |

### How two of the checks decide

**Near duplicates.** The numeric columns are first put on one scale, using the mean and spread of the training
rows. For each test row, LeakDeflator finds the closest training row; rows are only compared with rows that have
the same values in the text columns. A test row is a near copy when that distance is below a bar: 0.10 times the
typical distance between neighbouring training rows when the data has at least six numeric columns, and 0.05
with fewer, because with few columns unrelated rows land close to each other by chance. With one or two numeric
columns the window also asks you to look at the rows before removing them. Exact copies are counted separately,
as exact duplicates. The bars were set on simulated data and on our benchmark's development runs, then judged on
held-back runs. On that benchmark, near copies were flagged in 9% of the runs that had none planted, almost all
of them in data oversampled with SMOTE, whose synthetic rows are themselves close to real ones. From Python,
`audit.detect(near_ratio=0.05)` sets the bar by hand.

**Hidden groups.** When you give no group column, LeakDeflator looks for one or two columns with few distinct
values that together act as an unmarked ID, such as age and sex for repeated visits of the same patient. A
candidate counts when rows that share its value are each other's closest row in the other columns at least three
times more often than chance, and much more often than rows with nearby but different values, which rules out
smooth measurements such as neighbouring pixels. Columns that only say when a row was measured (weekday, month,
hour) are not candidates. The best candidate becomes the group column, and the rows are split again so that no
group is on both sides. The search fails when the ID is not in the data at all, when it takes more than two
columns, or when the rows of different people look too alike; on our benchmark it found half of the planted
hidden groups. So when you know the group column, give it: that is always better than the search. A found key
can also join several people into one group; the fix is then stricter than needed, and the corrected score is
on the cautious side.

## Limits

LeakDeflator reads data and split files, not code. So it does not see:

- preprocessing or feature selection fitted on all the data (*Check the preprocessing* only estimates its
  possible effect);
- a test set used again and again to choose between models;
- a test set that does not represent the real population (sampling bias).

It also has known detection limits, measured on our benchmark (LeakBench):

- it finds hidden groups in about half of the cases;
- it finds target proxies in about four cases out of five (78%);
- near copies are missed in very tightly packed data;
- its oversampling check needs numeric features, and cannot assess a table made only of 0/1 columns.

A missed leak cannot be measured, so its inflation is missing from the result.

## Questions

**Why did it take long?** Every combination of fixes is scored and then resampled (2,000 bootstrap samples by
default), so the time doubles with each extra leak. Fewer bootstrap samples are faster but less exact.

**My data comes from R, SPSS or Excel. Does that matter?** No. LeakDeflator only needs the files.

**Can the corrected score be higher than the leaky one?** Yes. Removing rows changes which cases are scored,
and a small negative inflation within its interval means no measurable inflation.

**Where can I report a problem?** On the Issues page of the LeakDeflator repository on GitHub.
