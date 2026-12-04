# Clean-base checks (independent of LeakDeflator)

Worst value over seeds. Near ratio: median distance from a test row to its nearest training row divided by the median distance between neighbouring training rows.

| Dataset | Exact copies | Near copies | Near ratio (lowest) | Strongest feature | Its score | Full model | Entities in both | Time ordered | Identical columns |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| breast_cancer | 0 | 0 | 0.96 | worst perimeter | 0.983 | 0.994 | - | - | 0 |
| digits | 0 | 0 | 0.93 | pixel_6_4 | 0.792 | 0.987 | - | - | 6 |
| diabetes | 0 | 0 | 0.95 | bmi | 0.417 | 0.391 | - | - | 0 |
| synthetic | 0 | 0 | 0.94 | f3 | 0.903 | 0.946 | - | - | 0 |
| parkinsons | 0 | 0 | 1.08 | sex | -0.013 | -0.495 | 0 | - | 0 |
| har | 0 | 0 | 0.99 | f050 | 0.985 | 0.943 | 0 | - | 21 |
| bike | 0 | 0 | 2.23 | hr | 0.721 | 0.724 | - | yes | 1 |
| appliances | 0 | 0 | 2.01 | RH_2 | 0.191 | -0.495 | - | yes | 1 |
| wine | 0 | 0 | 0.90 | alcohol | 0.838 | 0.779 | - | - | 0 |
| abalone | 0 | 1 | 0.88 | shell_weight | 0.483 | 0.439 | - | - | 0 |