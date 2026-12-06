# Paper assets

Built by `python benchmarks/paper_assets.py` from `benchmarks/results/paper/`. Do not edit these files by hand:
rebuild them after a new paper run.

| File | Content | Source |
| --- | --- | --- |
| F1_architecture (.pdf, .png) | How LeakDeflator works, from inputs to the report (built only where rsvg-convert is installed) | docs/images/architecture.svg |
| F2 (in docs/images/) | Screenshots of the desktop window on the Parkinson's example | docs/make_screenshots.py |
| T1_taxonomy (.md, .tex) | Kapoor & Narayanan's leakage types, plus test-set reuse, against each tool | comparison/comparison_runs.csv and the tools' documentation |
| T2_comparison (.md, .tex) | Detection by each tool on planted data and generated scripts; false alarms | comparison/comparison_runs.csv |
| T3_leakbench (.md, .tex) | LeakBench detection, and recovery of the true inflation with interval coverage | leakbench_runs.csv |
| F3_detection (.pdf, .png) | LeakBench detection rate per leak type | leakbench_runs.csv |
| F4_oversampling_robustness (.pdf, .png) | Oversampling detection as the stored data gets coarser | oversampling_robustness.csv |
| F5_recovery (.pdf, .png) | Inflation estimated by LeakDeflator against the true inflation, one panel per kind of score | leakbench_runs.csv |

PDF files are for the manuscript, PNG files for viewing. LaTeX tables carry their note as a comment.
