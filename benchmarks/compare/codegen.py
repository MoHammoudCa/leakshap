"""Leaky and clean Python scripts for the code-reading tools (Yang et al., LeakageDetector).

Each code-level scenario is a short, ordinary scikit-learn script in two versions: the leaky one and its clean
twin, which differ only in the leak. The script reads `data.csv` and ends with

    model = <model>.fit(X_fit, y_fit)
    score = <metric>(y_eval, <prediction>)

The *analysis* version is exactly that (what the code tools read). The *runnable* version adds a few lines at
the end that save the rows the model was trained and scored on (`evaluated.csv`) and the score (`score.json`),
so the data tools can be run on the same case and the leak's effect can be measured.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from leakbench.datasets import ENTITY, TARGET, TIME
from leakbench.plant import build

HEADER = """import pandas as pd
{imports}

data = pd.read_csv("data.csv")
X = data.drop(columns=[{drop}])
y = data["y"]
"""

MODEL = {"classification": "LogisticRegression(max_iter=5000)", "regression": "Ridge()"}
TUNED = {"classification": "LogisticRegression(C={value}, max_iter=5000)", "regression": "Ridge(alpha={value})"}
MODEL_IMPORT = {"classification": "from sklearn.linear_model import LogisticRegression\nfrom sklearn.metrics import roc_auc_score",
                "regression": "from sklearn.linear_model import Ridge\nfrom sklearn.metrics import r2_score"}
SCORE = {"classification": "roc_auc_score({y}, {model}.predict_proba({X})[:, 1])",
         "regression": "r2_score({y}, {model}.predict({X}))"}
SELECT_SCORE = {"classification": "f_classif", "regression": "f_regression"}

SPLIT = "train_test_split({X}, {y}, test_size=0.25, random_state=0)"
FIT = """model = {model}.fit(X_fit, y_fit)
score = {score}
print(score)
"""

# The code-level scenarios: name -> (planted leak, leaky body, clean body, extra imports, datasets).
# Bodies use {model}, {split_xy}, {score_*} placeholders filled per task.
BODIES = {
    "oversampling_code": (
        "from imblearn.over_sampling import SMOTE\nfrom sklearn.model_selection import train_test_split",
        """X_res, y_res = SMOTE(random_state=0).fit_resample(X, y)
X_fit, X_eval, y_fit, y_eval = train_test_split(X_res, y_res, test_size=0.25, random_state=0)
""",
        """X_train, X_eval, y_train, y_eval = train_test_split(X, y, test_size=0.25, random_state=0)
X_fit, y_fit = SMOTE(random_state=0).fit_resample(X_train, y_train)
"""),
    "preprocessing_code": (
        "from sklearn.model_selection import train_test_split\nfrom sklearn.preprocessing import StandardScaler",
        """X_scaled = StandardScaler().fit_transform(X)
X_fit, X_eval, y_fit, y_eval = train_test_split(X_scaled, y, test_size=0.25, random_state=0)
""",
        """X_train, X_test, y_fit, y_eval = train_test_split(X, y, test_size=0.25, random_state=0)
scaler = StandardScaler().fit(X_train)
X_fit = scaler.transform(X_train)
X_eval = scaler.transform(X_test)
"""),
    "selection_code": (
        "from sklearn.feature_selection import SelectKBest, {select}\nfrom sklearn.model_selection import train_test_split",
        """selector = SelectKBest({select}, k=5).fit(X, y)
X_selected = selector.transform(X)
X_fit, X_eval, y_fit, y_eval = train_test_split(X_selected, y, test_size=0.25, random_state=0)
""",
        """X_train, X_test, y_fit, y_eval = train_test_split(X, y, test_size=0.25, random_state=0)
selector = SelectKBest({select}, k=5).fit(X_train, y_fit)
X_fit = selector.transform(X_train)
X_eval = selector.transform(X_test)
"""),
    "multi_test_code": (
        "from sklearn.model_selection import train_test_split",
        """X_fit, X_eval, y_fit, y_eval = train_test_split(X, y, test_size=0.25, random_state=0)
best_score, best_value = None, None
for value in [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]:
    candidate = {tuned}.fit(X_fit, y_fit)
    candidate_score = {score_candidate_test}
    if best_score is None or candidate_score > best_score:
        best_score, best_value = candidate_score, value
value = best_value
""",
        """X_fit, X_eval, y_fit, y_eval = train_test_split(X, y, test_size=0.25, random_state=0)
X_part, X_val, y_part, y_val = train_test_split(X_fit, y_fit, test_size=0.25, random_state=1)
best_score, best_value = None, None
for value in [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]:
    candidate = {tuned}.fit(X_part, y_part)
    candidate_score = {score_candidate_val}
    if best_score is None or candidate_score > best_score:
        best_score, best_value = candidate_score, value
value = best_value
"""),
    "split_groups_code": (
        "from sklearn.model_selection import GroupShuffleSplit, train_test_split",
        """X = X.drop(columns=["entity"])
X_fit, X_eval, y_fit, y_eval = train_test_split(X, y, test_size=0.25, random_state=0)
""",
        """groups = X["entity"]
X = X.drop(columns=["entity"])
splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=0)
train_index, test_index = next(splitter.split(X, y, groups))
X_fit, X_eval = X.iloc[train_index], X.iloc[test_index]
y_fit, y_eval = y.iloc[train_index], y.iloc[test_index]
"""),
    "split_time_code": (
        "from sklearn.model_selection import train_test_split",
        """X = X.drop(columns=["time"])
X_fit, X_eval, y_fit, y_eval = train_test_split(X, y, test_size=0.25, random_state=0)
""",
        """data = data.sort_values("time")
X = data.drop(columns=["y", "time"])
y = data["y"]
cut = int(len(data) * 0.75)
X_fit, X_eval = X.iloc[:cut], X.iloc[cut:]
y_fit, y_eval = y.iloc[:cut], y.iloc[cut:]
"""),
    "duplicates_code": (
        "from sklearn.model_selection import train_test_split",
        """X_fit, X_eval, y_fit, y_eval = train_test_split(X, y, test_size=0.25, random_state=0)
""",
        """X_fit, X_eval, y_fit, y_eval = train_test_split(X, y, test_size=0.25, random_state=0)
"""),
}

# which datasets each code-level scenario is written for
DATASETS = {
    "oversampling_code": ["breast_cancer", "synthetic"],
    "preprocessing_code": ["breast_cancer", "synthetic", "diabetes"],
    "selection_code": ["breast_cancer", "synthetic", "diabetes"],
    "multi_test_code": ["breast_cancer", "synthetic", "diabetes"],
    "split_groups_code": ["parkinsons"],
    "split_time_code": ["bike"],
    "duplicates_code": ["synthetic"],
}

EXPORT = '''

# --- added by LeakBench for the data tools: the rows the model was trained and scored on ---
import json as _json
import numpy as _np
def _frame(part, target, index_source):
    values = _np.asarray(part, dtype=float)
    columns = list(part.columns) if hasattr(part, "columns") else ["x%d" % i for i in range(values.shape[1])]
    out = pd.DataFrame(values, columns=columns)
    out["y"] = _np.asarray(target)
    for extra in ("entity", "time"):
        if extra in data.columns and hasattr(index_source, "index") and len(index_source) == len(out):
            out[extra] = data.loc[index_source.index, extra].to_numpy()
    return out
_fit = _frame(X_fit, y_fit, X_fit).assign(__split__="train")
_eval = _frame(X_eval, y_eval, X_eval).assign(__split__="test")
pd.concat([_fit, _eval], ignore_index=True).to_csv("evaluated.csv", index=False)
with open("score.json", "w") as _f:
    _json.dump({"score": float(score)}, _f)
'''


@dataclass(frozen=True)
class Script:
    scenario: str      # a key of BODIES
    dataset: str
    variant: str       # "leaky" or "clean"
    task: str          # "classification" or "regression"
    text: str          # what the code tools read

    @property
    def name(self) -> str:
        return f"{self.scenario}__{self.dataset}__{self.variant}"

    @property
    def runnable(self) -> str:
        return self.text + EXPORT


# the tasks of the datasets in DATASETS, written out so that listing the scripts needs no data files
TASKS = {"breast_cancer": "classification", "synthetic": "classification", "diabetes": "regression",
         "parkinsons": "regression", "bike": "regression"}


def task_kind(name: str) -> str:
    return TASKS[name]


def script(scenario: str, name: str, variant: str) -> Script:
    imports, leaky, clean = BODIES[scenario]
    task = task_kind(name)
    body = leaky if variant == "leaky" else clean
    drop = ['"y"']
    fill = {
        "select": SELECT_SCORE[task],
        "tuned": TUNED[task].format(value="value"),
        "score_candidate_test": SCORE[task].format(y="y_eval", model="candidate", X="X_eval"),
        "score_candidate_val": SCORE[task].format(y="y_val", model="candidate", X="X_val"),
    }
    model = TUNED[task].format(value="value") if scenario == "multi_test_code" else MODEL[task]
    text = (HEADER.format(imports=imports.format(**fill) + "\n" + MODEL_IMPORT[task], drop=", ".join(drop))
            + body.format(**fill)
            + FIT.format(model=model, score=SCORE[task].format(y="y_eval", model="model", X="X_eval")))
    return Script(scenario, name, variant, task, text)


def data_for(scenario: str, name: str, variant: str, seed: int = 0):
    """The table the script reads: the dataset's clean base rows (pooled), with planted copies for duplicates_code."""
    built = build(name, {"dup": "high"} if (scenario == "duplicates_code" and variant == "leaky") else {}, seed)
    frame = built.data.copy()
    keep = [c for c in frame.columns if c not in (ENTITY, TIME)]
    if scenario == "split_groups_code":
        keep.append(ENTITY)
    if scenario == "split_time_code":
        keep.append(TIME)
    frame = frame[keep]
    text = [c for c in frame.columns if frame[c].dtype == object and c not in (TARGET, TIME)]
    return frame.drop(columns=text)


def all_scripts() -> list[Script]:
    out = []
    for scenario, names in DATASETS.items():
        for name in names:
            for variant in ("leaky", "clean"):
                out.append(script(scenario, name, variant))
    return out


def notebook(text: str) -> str:
    """The script as a Jupyter notebook: one cell per block of lines separated by a blank line."""
    blocks = [b for b in text.strip().split("\n\n") if b.strip()]
    cells = [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
              "source": [line + "\n" for line in block.split("\n")][:-1] + [block.split("\n")[-1]]}
             for block in blocks]
    return json.dumps({"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                                    "name": "python3"}},
                       "nbformat": 4, "nbformat_minor": 5}, indent=1)


def write(item: Script, folder: Path, seed: int = 0) -> Path:
    """Write the analysis script, the runnable script, the notebook and data.csv into folder/<name>/."""
    case = folder / item.name
    case.mkdir(parents=True, exist_ok=True)
    (case / "script.py").write_text(item.text, encoding="utf-8")
    (case / "run_script.py").write_text(item.runnable, encoding="utf-8")
    (case / "script.ipynb").write_text(notebook(item.text), encoding="utf-8")
    data_for(item.scenario, item.dataset, item.variant, seed).to_csv(case / "data.csv", index=False)
    return case
