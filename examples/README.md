# Examples

Two real cases, each in its own folder with its data, a script and a README that states the result. They show
the two ways LeakDeflator is used: auditing your own work, and reviewing someone else's.

| Folder | Case | Mode | What it shows | Run time |
| --- | --- | --- | --- | --- |
| [parkinsons](parkinsons/README.md) | Parkinson's telemonitoring (UCI): 5,875 voice recordings of 42 patients, split at random by row | Your own work | Group leakage (every patient on both sides) and a target proxy that hide each other: each fix alone changes R² a little, both together take it from 0.996 to below zero | about 10 s |
| [ml_for_beginners](ml_for_beginners/README.md) | Microsoft's ML-For-Beginners cuisines lessons: SMOTE applied before the split, reported accuracy 0.80 | A review of someone else's result | A review of a published number with the author's predictions, checked against the known synthetic rows: the verdict and the "no inflation" estimate are right, and the oversampling check meets its limit on 0/1 data | about 30 s |

## Run an example

From the example's folder:

```bash
python run_audit.py          # parkinsons
python run_review.py         # ml_for_beginners
```

Each script prints what it found and writes the full report to the folder's `output/` subfolder, which is not
kept in the repository. Both cases can also be run in the desktop window: the README of each example says which
files and columns to choose. The [user guide](../docs/README.md) explains every step of the window.

## Data and licences

- Parkinson's telemonitoring: Tsanas and Little (2009), UCI Machine Learning Repository, CC BY 4.0.
- Cuisines: Microsoft ML-For-Beginners, MIT licence (notice in
  [ml_for_beginners/data](ml_for_beginners/data/LICENSE-ML-For-Beginners.txt)).
