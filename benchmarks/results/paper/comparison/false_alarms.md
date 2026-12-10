# LeakDeflator's alarms on the clean data cases

6 of the clean data cases of the comparison raised an alarm. Each is audited again with the current code: columns flagged for review left in (as LeakBench audits), and dropped (the worst case, a user who confirms every flag).

| Dataset | Seed | Checks that fire now | Flagged columns dropped | Inflation (95% interval) |
| --- | --- | --- | --- | --- |
| breast_cancer | 0 | target_proxy (5 columns) | no | +0.000 (+0.000 to +0.000) |
| breast_cancer | 0 | target_proxy (5 columns) | yes | +0.008 (+0.001 to +0.019) |
| breast_cancer | 1 | target_proxy (5 columns) | no | +0.000 (+0.000 to +0.000) |
| breast_cancer | 1 | target_proxy (5 columns) | yes | -0.002 (-0.008 to +0.003) |
| breast_cancer | 2 | target_proxy (7 columns) | no | +0.000 (+0.000 to +0.000) |
| breast_cancer | 2 | target_proxy (7 columns) | yes | +0.002 (-0.002 to +0.009) |
| har | 0 | target_proxy (2 columns) | no | +0.000 (+0.000 to +0.000) |
| har | 0 | target_proxy (2 columns) | yes | +0.000 (-0.006 to +0.005) |
| har | 2 | target_proxy (3 columns) | no | +0.000 (+0.000 to +0.000) |
| har | 2 | target_proxy (3 columns) | yes | -0.003 (-0.035 to +0.020) |
| abalone | 2 | near_duplicates (1 rows) | no | +0.019 (+0.000 to +0.067) |
| abalone | 2 | near_duplicates (1 rows) | yes | +0.019 (+0.000 to +0.067) |
