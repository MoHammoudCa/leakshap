"""The capability matrix: what each tool's own documentation says it can see, before any run.

Values: "sees", "partly", "cannot", or a short description. The observed detection rates from the comparison
run are added next to these rows in the report, so a reader can see where the runs agree with the documentation.
"""
from __future__ import annotations

TOOLS = ["leakdeflator", "deepchecks", "yang", "leakagedetector", "bioleak", "leakr", "borg"]
NAMES = {"leakdeflator": "LeakDeflator", "deepchecks": "Deepchecks", "yang": "Yang et al.",
         "leakagedetector": "LeakageDetector", "bioleak": "bioLeak", "leakr": "leakr", "borg": "BORG"}

SOURCES = {
    "leakdeflator": "LeakDeflator documentation (README, docs/) in this repository",
    "deepchecks": "Deepchecks documentation, tabular checks gallery, version 0.19 (docs.deepchecks.com/0.19)",
    "yang": "Yang et al., Data Leakage in Notebooks: Static Detection and Better Processes, ASE 2022 "
            "(arXiv:2209.03345), and README of github.com/malusamayo/leakage-analysis at a7d038b",
    "leakagedetector": "Truong et al., LeakageDetector 2.0, ICSME 2025 (arXiv:2509.15971), and README of "
                       "github.com/SE4AIResearch/DataLeakage_JupyterNotebook_Fall2024 at b296a02",
    "bioleak": "bioLeak README and vignette 'bioLeak-intro' (sections make_split_plan, audit_leakage, delta_lsi), "
               "github.com/selcukorkmaz/bioLeak at 55a2193 (version 0.4.1)",
    "leakr": "leakr 0.1.0 reference manual and README on CRAN (published 26 October 2025), "
             "github.com/cherylisabella/leakr at tag v0.1.0",
    "borg": "BORG 0.3.1 reference manual and README on CRAN (29 March 2026), github.com/gcol33/BORG at tag v0.3.1",
}

# (row label, category used for the observed rate, documented capability per tool)
ROWS = [
    ("Same or near-identical rows in train and test", "overlap",
     {"leakdeflator": "sees", "deepchecks": "partly (exact copies)", "yang": "cannot (reads code)",
      "leakagedetector": "cannot (reads code)", "bioleak": "sees",
      "leakr": "sees (train/test contamination; exact and near duplicates)", "borg": "sees (index overlap, duplicate rows)"}),
    ("Oversampling before the split", "oversampling",
     {"leakdeflator": "sees (in the data)", "deepchecks": "cannot", "yang": "sees (in the code)",
      "leakagedetector": "sees (in the code)", "bioleak": "partly (as near duplicates)",
      "leakr": "not documented", "borg": "not documented"}),
    ("Entity on both sides (group column known)", "group",
     {"leakdeflator": "sees", "deepchecks": "cannot", "yang": "cannot", "leakagedetector": "cannot",
      "bioleak": "prevents with grouped splits; audit sees near duplicates",
      "leakr": "partly (shared IDs between training and test)", "borg": "sees, given a group column"}),
    ("Entity on both sides (no group column)", "group",
     {"leakdeflator": "sees (hidden-group search)", "deepchecks": "cannot", "yang": "cannot",
      "leakagedetector": "cannot", "bioleak": "cannot (needs the group column)",
      "leakr": "cannot", "borg": "cannot (needs the group column)"}),
    ("Test rows older than training rows", "time",
     {"leakdeflator": "sees (with a time column)", "deepchecks": "sees (with a date column)", "yang": "cannot",
      "leakagedetector": "cannot", "bioleak": "prevents with time-ordered splits",
      "leakr": "sees (temporal detector, with a time column)", "borg": "sees (with a time column)"}),
    ("A feature that stands in for the target", "proxy",
     {"leakdeflator": "sees", "deepchecks": "sees", "yang": "cannot", "leakagedetector": "cannot",
      "bioleak": "sees (target leakage scan)",
      "leakr": "sees (target leakage)", "borg": "sees (correlation with the target)"}),
    ("Preprocessing or feature selection fitted on test data", "preprocessing",
     {"leakdeflator": "sees in the script, when it is given (script check)", "deepchecks": "cannot", "yang": "sees",
      "leakagedetector": "sees", "bioleak": "prevents (fits preprocessing inside folds); does not check user code",
      "leakr": "not documented", "borg": "sees in fitted preprocessing objects (scaler, PCA, recipe); not in user code"}),
    ("Test data reused to choose a model", "multi_test",
     {"leakdeflator": "sees in the script, when it is given (script check)", "deepchecks": "cannot", "yang": "sees",
      "leakagedetector": "sees",
      "bioleak": "prevents with nested resampling",
      "leakr": "not documented", "borg": "not documented"}),
    ("Estimates how much a leak inflates the score", None,
     {"leakdeflator": "yes: builds the corrected evaluation itself, one split or a predictions file, with an interval",
      "deepchecks": "no", "yang": "no", "leakagedetector": "no",
      "bioleak": "yes: Delta LSI between a naive and a guarded pipeline the user builds",
      "leakr": "no", "borg": "partly: compares random with blocked cross-validation it builds itself, not a given split"}),
    ("Splits the inflation between several leaks", None,
     {"leakdeflator": "yes (Shapley values with intervals)", "deepchecks": "no", "yang": "no",
      "leakagedetector": "no", "bioleak": "no", "leakr": "no", "borg": "no"}),
    ("What the user provides", None,
     {"leakdeflator": "data files and the split (or a predictions file), and the script if there is one, in a GUI "
                      "or command line",
      "deepchecks": "two DataFrames, in Python code", "yang": "a Python script, on the command line",
      "leakagedetector": "a Jupyter notebook, in VS Code", "bioleak": "data, metadata and two pipelines, in R code",
      "leakr": "a data frame and the split, in R code", "borg": "a data frame, the split and column names, in R code"}),
]
