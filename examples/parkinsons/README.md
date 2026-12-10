# Case study 1: Parkinson's telemonitoring

**Data:** Tsanas, A. & Little, M. (2009). Parkinsons Telemonitoring [Dataset]. UCI Machine Learning
Repository. https://doi.org/10.24432/C5ZS3N. License: CC BY 4.0.

5,875 voice recordings from 42 patients. Target: `motor_UPDRS`.

**Setup:** `random_split.csv` is a naive 80/20 split by row (seed 0), the way many published
analyses split this data. It puts every patient in both train and test.

**What LeakDeflator finds:** group leakage (all 42 patients in both splits) and a target proxy
(`total_UPDRS` contains `motor_UPDRS`). Each fix alone changes R² a little; together they take it
from 0.996 to below zero, and the large positive interaction shows the two leaks mask each other.

Run `python run_audit.py`.

**In the desktop window:** choose the data file `parkinsons_updrs.data`, the split *In a separate file*
`random_split.csv`, `motor_UPDRS` under *The model predicts* and `subject#` under *Rows belong to*. Click
*Look for leaks*, tick `total_UPDRS`, then *Measure the inflation*. The [user guide](../../docs/README.md)'s screenshots show this case.

## A check with grouped cross-validation

`python grouped_cv.py` (about a minute) repeats the corrected evaluation by grouped 5-fold cross-validation
over all 42 patients, so every patient is tested once, and gives R² and RMSE in UPDRS points with intervals
from a bootstrap over patients. It writes `grouped_cv.md`. On this split it gives R² -0.498 (-1.159 to
-0.058) and RMSE 9.9 points, against 0.996 and 0.54 points as reported; LeakDeflator's own corrected
estimate, -0.786 (-6.804 to 0.527), agrees with it, with the wider interval of a smaller test set.
