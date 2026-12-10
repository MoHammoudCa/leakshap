# Leave-one-dataset-out choice of the tuned thresholds

1040 development audits (seeds 0 to 9) and 1040 judged audits (seeds 200 to 209), detection only. The offline rules reproduce the detectors' own decisions in 100.0% of audits (near copies) and 100.0% (proxies).

Rule, fixed before the run: the grid value with the highest detection among those with no more false flags than the shipped value on the nine training datasets; ties to the shipped value.

Same rule on all ten datasets: near bar 0.1 (six or more numeric features), not testable (every LeakBench dataset has six or more) (fewer); alone_min 0.5. Shipped: 0.1, 0.05 and 0.5. The bar for fewer features was set on simulated data (WP9), not on LeakBench.

| Held out | Near bar chosen (shipped) | Near detected, LODO / shipped | Near false flags, LODO / shipped | alone_min chosen | Proxy detected, LODO / shipped | Genuine columns flagged per audit, LODO / shipped |
| --- | --- | --- | --- | --- | --- | --- |
| abalone | 0.1 (0.1) | 100% / 100% | 0% / 0% | 0.5 | 75% / 75% | 0.00 / 0.00 |
| appliances | 0.1 (0.1) | 100% / 100% | 0% / 0% | 0.5 | 60% / 60% | 0.00 / 0.00 |
| bike | 0.1 (0.1) | 100% / 100% | 0% / 0% | 0.5 | 67% / 67% | 0.00 / 0.00 |
| breast_cancer | 0.1 (0.1) | 100% / 100% | 20% / 20% | n/a (classification) |  /  |  /  |
| diabetes | 0.1 (0.1) | 100% / 100% | 0% / 0% | 0.5 | 75% / 75% | 0.00 / 0.00 |
| digits | 0.1 (0.1) | 100% / 100% | 13% / 13% | n/a (classification) |  /  |  /  |
| har | 0.1 (0.1) | 100% / 100% | 7% / 7% | n/a (classification) |  /  |  /  |
| parkinsons | 0.1 (0.1) | 100% / 100% | 0% / 0% | 0.5 | 100% / 100% | 0.00 / 0.00 |
| synthetic | 0.1 (0.1) | 100% / 100% | 20% / 20% | n/a (classification) |  /  |  /  |
| wine | 0.1 (0.1) | 100% / 100% | 22% / 22% | n/a (classification) |  /  |  /  |

## Coverage with the thresholds chosen without each dataset

No judged run changes detection under its fold's values, so coverage is the shipped values' by construction: 97.2% of runs when every leak is found and 89.4% over all 880 runs with a planted leak.
