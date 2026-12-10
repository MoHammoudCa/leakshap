# Audit run time by number of leaks

Synthetic dataset, tool defaults (2,000 bootstrap samples, 5 seed repeats), three audits per size, one process on a two-core machine.

| leaks_planted | leaks | players | refit_players | combinations | model_fits_per_split | median_seconds | max_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | dup | 1 | 0 | 2 | 1 | 1.0 | 1.3 |
| 2 | dup+near | 2 | 0 | 4 | 1 | 1.3 | 1.4 |
| 3 | dup+near+group | 3 | 1 | 8 | 2 | 11.7 | 12.0 |
| 4 | dup+near+group+proxy | 4 | 2 | 16 | 4 | 17.5 | 19.6 |
| 5 | dup+near+group+proxy+smote | 4 | 2 | 16 | 4 | 31.4 | 32.4 |
| 6 | dup+near+group+proxy+smote+id | 4 | 2 | 16 | 4 | 30.5 | 31.5 |
| 7 | dup+near+group+proxy+smote+id+missing | 5 | 3 | 32 | 8 | 61.3 | 61.3 |
| 8 | dup+near+group+proxy+smote+id+missing+tenc | 6 | 4 | 64 | 16 | 168.8 | 174.0 |
