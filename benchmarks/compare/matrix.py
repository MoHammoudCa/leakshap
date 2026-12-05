"""The capability matrix: what each tool's own documentation says it can see, before any run.

Values: "sees", "partly", "cannot", or a short description. The observed detection rates from the comparison
run are added next to these rows in the report, so a reader can see where the runs agree with the documentation.
"""
from __future__ import annotations

TOOLS = ["leakdeflator", "deepchecks", "yang", "leakagedetector", "bioleak"]
NAMES = {"leakdeflator": "LeakDeflator", "deepchecks": "Deepchecks", "yang": "Yang et al.",
         "leakagedetector": "LeakageDetector", "bioleak": "bioLeak"}

SOURCES = {
    "leakdeflator": "LeakDeflator documentation (README, docs/) in this repository",
    "deepchecks": "Deepchecks documentation, tabular checks gallery, version 0.19 (docs.deepchecks.com/0.19)",
    "yang": "Yang et al., Data Leakage in Notebooks: Static Detection and Better Processes, ASE 2022 "
            "(arXiv:2209.03345), and README of github.com/malusamayo/leakage-analysis at a7d038b",
    "leakagedetector": "Truong et al., LeakageDetector 2.0, ICSME 2025 (arXiv:2509.15971), and README of "
                       "github.com/SE4AIResearch/DataLeakage_JupyterNotebook_Fall2024 at b296a02",
    "bioleak": "bioLeak README and vignette 'bioLeak-intro' (sections make_split_plan, audit_leakage, delta_lsi), "
               "github.com/selcukorkmaz/bioLeak at 55a2193 (version 0.4.1)",
}

# (row label, category used for the observed rate, documented capability per tool)
ROWS = [
    ("Same or near-identical rows in train and test", "overlap",
     {"leakdeflator": "sees", "deepchecks": "partly (exact copies)", "yang": "cannot (reads code)",
      "leakagedetector": "cannot (reads code)", "bioleak": "sees"}),
    ("Oversampling before the split", "oversampling",
     {"leakdeflator": "sees (in the data)", "deepchecks": "cannot", "yang": "sees (in the code)",
      "leakagedetector": "sees (in the code)", "bioleak": "partly (as near duplicates)"}),
    ("Entity on both sides (group column known)", "group",
     {"leakdeflator": "sees", "deepchecks": "cannot", "yang": "cannot", "leakagedetector": "cannot",
      "bioleak": "prevents with grouped splits; audit sees near duplicates"}),
    ("Entity on both sides (no group column)", "group",
     {"leakdeflator": "sees (hidden-group search)", "deepchecks": "cannot", "yang": "cannot",
      "leakagedetector": "cannot", "bioleak": "cannot (needs the group column)"}),
    ("Test rows older than training rows", "time",
     {"leakdeflator": "sees (with a time column)", "deepchecks": "sees (with a date column)", "yang": "cannot",
      "leakagedetector": "cannot", "bioleak": "prevents with time-ordered splits"}),
    ("A feature that stands in for the target", "proxy",
     {"leakdeflator": "sees", "deepchecks": "sees", "yang": "cannot", "leakagedetector": "cannot",
      "bioleak": "sees (target leakage scan)"}),
    ("Preprocessing or feature selection fitted on test data", "preprocessing",
     {"leakdeflator": "cannot (reads data, not code)", "deepchecks": "cannot", "yang": "sees",
      "leakagedetector": "sees", "bioleak": "prevents (fits preprocessing inside folds); does not check user code"}),
    ("Test data reused to choose a model", "multi_test",
     {"leakdeflator": "cannot", "deepchecks": "cannot", "yang": "sees", "leakagedetector": "sees",
      "bioleak": "prevents with nested resampling"}),
    ("Estimates how much a leak inflates the score", None,
     {"leakdeflator": "yes: builds the corrected evaluation itself, one split or a predictions file, with an interval",
      "deepchecks": "no", "yang": "no", "leakagedetector": "no",
      "bioleak": "yes: Delta LSI between a naive and a guarded pipeline the user builds"}),
    ("Splits the inflation between several leaks", None,
     {"leakdeflator": "yes (Shapley values with intervals)", "deepchecks": "no", "yang": "no",
      "leakagedetector": "no", "bioleak": "no"}),
    ("What the user provides", None,
     {"leakdeflator": "data files and the split (or a predictions file), in a GUI or command line",
      "deepchecks": "two DataFrames, in Python code", "yang": "a Python script, on the command line",
      "leakagedetector": "a Jupyter notebook, in VS Code", "bioleak": "data, metadata and two pipelines, in R code"}),
]
