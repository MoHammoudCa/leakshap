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
   `pip install "leakdeflator[gui] @ git+https://github.com/MoHammoudCa/leakshap.git"`.

## Open the window

In the terminal, type `leakdeflator-gui` and press Enter. The window has three tabs, used in order:
**1. Inputs**, **2. Findings** and **3. Results**. Long steps run in the background, show their progress at the
bottom, and can be stopped with **Cancel**.

## Prepare your files

| File | What it holds | Needed? |
| --- | --- | --- |
| Data file | One row per example, one column per feature, plus the column the model predicts (the *target*). CSV, Excel or Parquet. | Yes |
| Split | Which rows were used for training and which for testing: either a column in the data file, or a separate file with two columns, `row_id` and `split` (values `train` and `test`). | Yes |
| Predictions file | The model's predictions for the test rows: `row_id`, `prediction`, and for classification optionally `score` (a probability). | No |

`row_id` is the row's number in the data file, starting at 0, or the value of a row-ID column you choose.

## Audit your own work

![The Inputs tab, auditing your own work on the Parkinson's example](images/gui_inputs_own_work.png)

1. On the **Inputs** tab, keep **Audit my own work** selected.
2. Click **Browse…** next to *Data file* and choose your data. The columns are read in a moment.
3. Choose the split: **Column in the data file** (pick the column) or **Separate split file** (browse to it).
4. Choose the **Target**: the column the model predicts.
5. If your rows belong to people, patients, users or machines, choose that column as the **Group / entity ID**.
   **Suggest group columns** proposes candidates. If rows have a date, choose the **Time column**.
   Without a group column, LeakDeflator searches for a hidden one itself.
6. Leave the **Options** as they are unless you have a reason to change them.
7. Click **Detect leaks**.

![The Findings tab: group leakage and a target proxy found](images/gui_findings.png)

The **Findings** tab lists what each check found, in red when it found a leak. Some features are flagged as
possible **target proxies**: columns that predict the target almost on their own. Only you can tell whether such
a column would really be available when the model is used, so LeakDeflator never removes one by itself.
**Tick a flagged column only if it would not be available at prediction time.** Then click
**Quantify inflation**.

![The Results tab: scores, each leak's share and how the leaks combine](images/gui_results.png)

## Review someone else's files

Use this when you are checking a score that someone else reported, for example as a reviewer of a paper.

![The Inputs tab in reviewer mode, with the reported score and its metric](images/gui_inputs_review.png)

1. Choose **Review someone else's files**.
2. Type the **Reported score** as it is written (for example `0.97` or `97%`) and choose its **Reported metric**
   (for example `accuracy`, `auc` or `r2`).
3. Choose the files they shared, as above. If they shared their **predictions**, add them: LeakDeflator then
   checks their own model's predictions without retraining anything.
4. Click **Detect leaks**, confirm any target proxies, and click **Quantify inflation**.

The **Results** tab then opens with a verdict:

- **consistent** (green): the reported number fits the score the shared files give;
- **could not be reproduced** (red): it does not, and everything below is about the files you were given,
  not about the paper's number.

What the corrected score describes depends on what you have:

| You have | The corrected score is |
| --- | --- |
| Their predictions | their predictions, scored only on the test rows that survive the fixes |
| No predictions | a stand-in model trained on their split and then on the corrected split; it is not their model |

[Case study 2](../examples/ml_for_beginners/README.md) shows a full review of a published tutorial.

## Read the results

| Item | What it means |
| --- | --- |
| Leaky score | the score with the leaks still in |
| Corrected score | the score after every fix |
| Inflation | leaky minus corrected: how much the leaks added. Near 0 means the leaks did not change the score. |
| 95% interval | the range the number would likely fall in if the data were drawn again. An interval that includes 0 means the inflation may be zero. |
| Shapley share | each leak's part of the inflation; the shares add up to the inflation |
| Fixed alone | the change when only this leak is fixed |
| Left unfixed | the change when every other leak is fixed but this one is left in |
| Interaction | how two leaks combine. A large value means they hide or strengthen each other, so fixing one alone tells you little. |
| No-skill score | what a model that learned nothing would score, for comparison |

When a number rests on fewer than 10 independent units (for example 9 patients), its interval is less exact,
and the summary says so.

**Preprocessing check** estimates how much scaling or feature selection fitted on all the data could have
added. Such steps happen in code and leave no trace in the files, so this is a separate estimate, not part of
the shares.

## Save the results

**Export report…** writes a folder with:

| File | Use |
| --- | --- |
| `report.json` | every number of the audit |
| `reviewer_report.md`, `reviewer_report.html` | in a review: a one-page report to attach to your review |
| `cleaned_data.csv` | your data without the rows the fixes removed |
| `removed_rows.csv` | each removed row and the reason |
| `fixed_split.csv` | a leak-free train/test split |
| `reproduce.py` | re-runs the audit from the folder alone |
| `safe_pipeline.py`, `model_info_sheet.md` | a starting point for a leak-free pipeline, and a checklist for reporting it |
| `environment.txt` | the software versions used |

Tick **Copy the input files into the report folder** to keep the inputs with the report.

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

## Limits

LeakDeflator reads data and split files, not code. So it does not see:

- preprocessing or feature selection fitted on all the data (the *Preprocessing check* only estimates its
  possible effect);
- a test set used again and again to choose between models;
- a test set that does not represent the real population (sampling bias).

It also has known detection limits, measured on our benchmark (LeakBench):

- it finds hidden groups in about half of the cases;
- it finds target proxies in 70% of cases, fewer in weak regression models;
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
