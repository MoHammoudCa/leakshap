# Audit run time by number of leaks

Synthetic dataset, tool defaults (2,000 bootstrap samples, 5 seed repeats), three audits per size, one process on a two-core machine.

| leaks_planted | leaks | players | refit_players | combinations | model_fits_per_split | median_seconds | max_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | dup | 1 | 0 | 2 | 1 | 1.1 | 1.1 |
| 2 | dup+near | 2 | 0 | 4 | 1 | 1.4 | 1.5 |
| 3 | dup+near+group | 3 | 1 | 8 | 2 | 10.8 | 11.6 |
| 4 | dup+near+group+proxy | 4 | 2 | 16 | 4 | 14.5 | 14.7 |
| 5 | dup+near+group+proxy+smote | 4 | 2 | 16 | 4 | 25.6 | 27.1 |
| 6 | dup+near+group+proxy+smote+id | 4 | 2 | 16 | 4 | 24.5 | 25.5 |
| 7 | dup+near+group+proxy+smote+id+missing | 5 | 3 | 32 | 8 | 46.6 | 49.7 |
| 8 | dup+near+group+proxy+smote+id+missing+tenc | 6 | 4 | 64 | 16 | 156.5 | 165.2 |
