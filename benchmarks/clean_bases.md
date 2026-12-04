# Clean bases: how each dataset is made leak-free

LeakBench plants leaks on a *clean base*: rows of a public dataset, prepared so that nothing in them
leaks before a leak is planted. This file records every preparation decision and why it was taken.
The paper run checks each base in two separate ways:

- **Independent checks** (`leakbench/checks.py`, pandas and scikit-learn only, not LeakDeflator):
  exact and near copies across the split, the strongest single feature, entity overlap, time order and
  identical columns. Output: `results/paper/clean_base_checks.md`.
- **LeakDeflator's own audit** of the base (the `clean` scenario of every dataset). Anything it flags
  there is a false alarm, reported in `results/paper/leakbench_summary.md` under "Clean bases".

The true inflation of a scenario is its leaky score minus the score of its clean twin (same rows, same
leak-free split, nothing planted; see `leakbench/oracle.py`). A leak left in a base would be in both and
cancel out, but it would still change what the detectors see, so the bases are cleaned anyway.

## Every base

| Setting | Value | Why |
| --- | --- | --- |
| Size | 500 rows (480 on entity datasets) | Large enough for stable scores, small enough for 10 seeds × all scenarios |
| Test share | 25% | The usual hold-out size |
| Random streams | base `[seed, 0]`, planting `[seed, 1]`, other leak-free splits `[seed, 2, k]` | A scenario and its twin share the base exactly |

## Per dataset

| Dataset | Kind | Split of the clean base | Preparation |
| --- | --- | --- | --- |
| breast_cancer, digits, diabetes, synthetic | plain | random 75/25 | Built into scikit-learn; digits: 5–9 vs 0–4, constant pixels removed; synthetic: `make_classification`, 15% positives |
| parkinsons (UCI 189) | entity | by patient | `total_UPDRS` removed (a near copy of the target `motor_UPDRS`); 40 of 42 patients, 12 rows each |
| har (UCI 240) | entity | by person | Target **standing vs sitting** (activities 5 vs 4) only; all 30 people, 16 rows each |
| bike (UCI 275) | time | first 75% of a contiguous block, cut **between two days** | `instant` (a row counter) removed; `casual` and `registered` removed (they add up to the target) |
| appliances (UCI 374) | time | first 75% of a contiguous block, cut between two days | **Every 6th reading** kept (hourly), so the block covers about 3 weeks |
| wine (UCI 186) | plain | random 75/25 | Red and white joined with a `colour` column; **1,177 duplicate rows removed**; target quality ≥ 7 |
| abalone (UCI 1) | plain | random 75/25 | `sex` kept as text; target rings (regression) |

## Decisions taken during the build (WP4 plan v5)

1. **HAR target.** The first target, moving vs still, is separated perfectly (AUC 1.000) by many
   features, which leaves a planted leak nothing to inflate and makes dozens of genuine features look
   like proxies. Standing vs sitting is the hardest pair of activities (AUC about 0.94), so leaks can show.
2. **Time split between days.** Cutting inside a day put hours of the same day on both sides. Every
   time split now falls between two days.
3. **Appliances hourly.** 500 consecutive 10-minute readings cover 3.5 days, too short to learn from
   (R² far below zero). Hourly readings cover about 3 weeks, like Bike. The clean model is still
   weaker than predicting the mean on the last days (R² below 0): energy use is hard to forecast, and
   published scores on this dataset come from random splits.
4. **More patients, averaged truth.** With 20 patients, the clean score of a patient split ranged from
   R² −5.6 to 0.45 between splits, so a single twin made the truth mostly noise. Bases now use up to 40
   entities, the truth for group and hidden-group leaks is the average of 10 leak-free splits, and the
   paper run uses LeakDeflator's default 5 seed repeats, so its interval covers split-to-split variation.

## Known properties of the clean bases (not leaks)

- **HAR:** single gravity features separate standing from sitting almost as well as the full model
  (body orientation is the signal). The audit lists them for review; it never drops them. 21 of the source's
  561 feature columns repeat another column exactly.
- **Appliances:** `rv1` and `rv2` are identical random columns in the source (noise added by its authors).
- **Bike:** within one block `season` and `yr` are constant; calendar columns (weekday, month, hour) are
  shared between train and test by design, which is not leakage.
- **Abalone:** measurements are rounded, so a few test rows sit very close to a training row by chance.
