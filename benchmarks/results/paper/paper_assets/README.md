# Paper assets

Built by `python benchmarks/paper_assets.py` from `benchmarks/results/paper/`. Do not edit these files by hand:
rebuild them after a new paper run.

| File | Content | Source |
| --- | --- | --- |
| F1_architecture (.pdf, .png) | How LeakDeflator works, from inputs to the report (built only where rsvg-convert is installed) | docs/images/architecture.svg |
| F2 (in docs/images/) | Screenshots of the desktop window on the Parkinson's example | docs/make_screenshots.py |
| T1_taxonomy (.md, .tex) | Kapoor & Narayanan's leakage types, plus test-set reuse, against each tool | comparison/comparison_runs.csv and the tools' documentation |
| T2_comparison (.md, .tex) | Detection by each tool on planted data and generated scripts; false alarms | comparison/comparison_runs.csv |
| T3_leakbench (.md, .tex) | LeakBench detection, and recovery of the true inflation with interval coverage | detection/leakbench_runs.csv (the judged seeds 200 to 209) |
| T4_new_leaks (.md, .tex) | The three newest checks on their judged seeds, with their controls | new_leaks/leakbench_runs.csv |
| T5_script_checks (.md, .tex) | The script check, the other script tools and Yang et al.'s analysis on the notebooks Yang et al. labelled by hand | script_checks/final_run/script_compare_summary.md |
| F3_detection (.pdf, .png) | LeakBench detection rate per leak type | detection/leakbench_runs.csv |
| F4_oversampling_robustness (.pdf, .png) | Oversampling detection as the stored data gets coarser | oversampling_robustness.csv |
| F5_recovery (.pdf, .png) | Inflation estimated by LeakDeflator against the true inflation, one panel per kind of score | detection/leakbench_runs.csv |

PDF files are for the manuscript, PNG files for viewing. LaTeX tables carry their note as a comment.
