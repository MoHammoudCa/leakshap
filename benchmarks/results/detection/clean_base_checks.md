# Clean-base checks (independent of LeakDeflator)

Worst value over seeds. Near ratio: median distance from a test row to its nearest training row divided by the median distance between neighbouring training rows.

| Dataset | Exact copies | Near copies | Near ratio (lowest) | Strongest feature | Its score | Full model | Entities in both | Time ordered | Identical columns |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| breast_cancer | 0 | 0 | 0.95 | worst perimeter | 0.982 | 0.992 | - | - | 0 |
| digits | 0 | 0 | 0.97 | pixel_0_5 | 0.800 | 0.981 | - | - | 3 |
| diabetes | 0 | 0 | 0.92 | bmi | 0.372 | 0.328 | - | - | 0 |
| synthetic | 0 | 0 | 0.92 | f3 | 0.947 | 0.948 | - | - | 0 |
| parkinsons | 0 | 0 | 0.94 | age | 0.370 | -0.227 | 0 | - | 0 |
| har | 0 | 0 | 1.00 | f053 | 0.950 | 0.967 | 0 | - | 21 |
| bike | 0 | 0 | 2.12 | hr | 0.679 | 0.793 | - | yes | 1 |
| appliances | 0 | 0 | 1.73 | RH_8 | 0.194 | -0.880 | - | yes | 1 |
| wine | 0 | 0 | 0.93 | alcohol | 0.788 | 0.768 | - | - | 0 |
| abalone | 0 | 0 | 0.89 | shell_weight | 0.514 | 0.436 | - | - | 0 |