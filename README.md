# leakshap

**How much did data leakage inflate your score, and which leak caused it?**

leakshap audits a dataset and its train/test split for data leakage. It fixes each leak it finds, re-scores the model, and splits the inflation between the leakage types with Shapley values. It works from files alone, so it can audit work done in any language or tool, and its desktop interface needs no programming.

> Status: early development (v0.1.0.dev0). The detectors, the re-scoring engine, the Shapley game with pairwise interactions, bootstrap confidence intervals, file loading, reproducible reports and the desktop interface are in place.

## Installation

```bash
pip install leakshap            # core library (not on PyPI yet)
pip install "leakshap[gui]"     # with the desktop interface
```

For development:

```bash
git clone https://github.com/MoHammoudCa/leakshap.git
cd leakshap
pip install -e ".[dev]"
pytest --cov=src/leakshap/core
```

## Desktop interface

```bash
pip install "leakshap[gui]"
leakshap-gui              # or: python -m leakshap
```

The window follows the audit in three tabs:

1. **Inputs**: choose the data file, the split (a column or a separate file with `row_id` and `split`),
   the target and, if you have them, the group, time, row-ID and batch columns. Add a predictions file
   (`row_id`, `prediction`, optional `score`) to audit your own model without retraining.
2. **Findings**: what each detector found. Tick the flagged target proxies you confirm are not available at
   prediction time.
3. **Results**: the leaky and corrected scores with 95% confidence intervals, each leak's Shapley share with its
   interval, how pairs of leaks combine, a chart, and buttons to run the preprocessing check and export
   `report.json`, `reproduce.py` and `fixed_split.csv`.

Long steps run in the background and can be cancelled.

## Quick start

```python
import pandas as pd
from leakshap import AuditState, ExactDuplicateDetector, NearDuplicateDetector, GroupLeakageDetector

data = pd.read_csv("data.csv")
split = pd.read_csv("split.csv")["split"]          # one "train" / "test" label per row

state = AuditState.from_split_labels(data, target="y", split=split, group_col="patient_id", seed=42)

for detector in (ExactDuplicateDetector(), NearDuplicateDetector(), GroupLeakageDetector()):
    finding = detector.detect(state)
    print(finding.message)

fixed = GroupLeakageDetector().fix(state)           # a new, leak-free split
```

## Leakage types

| Type | Detected by | Fix |
| --- | --- | --- |
| Exact duplicates | Row hashes of the features shared by train and test | Drop the test copies |
| Near-duplicates | Test rows far closer to a training row than training rows are to each other | Drop the near copies |
| Group leakage | The same entity (patient, user, ...) in both splits | Re-split by group |
| Temporal leakage | Test rows older than some training rows | Re-split at a time cutoff |
| Target-proxy features | One feature alone predicts the target almost perfectly | Drop the features you confirm |

## License

MIT. See [LICENSE](LICENSE).

## Citation

See [CITATION.cff](CITATION.cff).
