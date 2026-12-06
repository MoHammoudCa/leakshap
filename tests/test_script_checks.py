"""The script checks: reading code for the leaks that leave no trace in the data."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from compare.script_cases import CASES  # noqa: E402

from leakdeflator.core.errors import InputError  # noqa: E402
from leakdeflator.script import LEAKS, check, check_text, read  # noqa: E402

BUILT = set(LEAKS)       # the rules that exist so far; the scripts of the others must at least be read without a fault


def case_id(case) -> str:
    return f"{case.rule}-{case.variant}-{case.name}"


def found(text: str) -> list:
    return [f for f in check_text(text, strict=True) if f.level == "found"]


@pytest.mark.parametrize("case", [c for c in CASES if c.leaky and c.rule in BUILT], ids=case_id)
def test_leaky_script_is_found(case):
    findings = found(case.text)
    assert case.rule in {f.rule for f in findings}
    assert {f.rule for f in findings} == {case.rule}       # and nothing else is claimed
    for f in findings:
        line = case.text.splitlines()[f.line - 1]
        assert line.strip() and not line.startswith(("import", "from"))      # points at a line of the user's work
        assert f.message.endswith(".") and f.fix and f.title


@pytest.mark.parametrize("case", [c for c in CASES if not c.leaky], ids=case_id)
def test_clean_script_is_left_alone(case):
    assert found(case.text) == []


@pytest.mark.parametrize("case", [c for c in CASES if c.leaky and c.rule not in BUILT], ids=case_id)
def test_scripts_of_later_rules_are_read_without_a_fault(case):
    assert all(f.rule in BUILT for f in check_text(case.text, strict=True))


SCALED_EARLY = '''import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

data = pd.read_csv("data.csv")
X, y = data.drop(columns=["y"]), data["y"]
X = StandardScaler().fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X, y)
print(LogisticRegression().fit(X_train, y_train).score(X_test, y_test))
'''


def test_a_finding_says_where_why_and_what_to_do():
    (finding,) = check_text(SCALED_EARLY)
    assert (finding.rule, finding.leak, finding.level, finding.line) == ("S1", "preprocessing_before_split", "found", 8)
    assert finding.title == "Preprocessing fitted before the split"
    assert "StandardScaler is fitted on all rows" in finding.message and "line 9" in finding.message
    assert "Pipeline" in finding.fix


def test_python_file_and_notebook_give_the_same_findings(tmp_path):
    script = tmp_path / "train.py"
    script.write_text(SCALED_EARLY)
    lines = SCALED_EARLY.splitlines(keepends=True)
    cells = [{"cell_type": "markdown", "source": ["# My model"]},
             {"cell_type": "code", "source": ["%matplotlib inline\n", "!pip install scikit-learn\n", *lines[:6]]},
             {"cell_type": "code", "source": "".join(lines[6:])}]
    notebook = tmp_path / "train.ipynb"
    notebook.write_text(json.dumps({"cells": cells, "nbformat": 4}))

    (from_script,) = check(script)
    (from_notebook,) = check(notebook)
    assert from_script.rule == from_notebook.rule == "S1"
    source = read(notebook)
    assert source.where(from_notebook.line) == "cell 2, line 2"       # the notebook's own numbering
    assert read(script).where(from_script.line) == "line 8"


def test_files_that_cannot_be_read_give_a_plain_message(tmp_path):
    with pytest.raises(InputError, match="was not found"):
        check(tmp_path / "missing.py")
    broken = tmp_path / "broken.py"
    broken.write_text("X = (1,\nprint(X)\n")
    with pytest.raises(InputError, match="not valid Python"):
        check(broken)
    not_a_notebook = tmp_path / "bad.ipynb"
    not_a_notebook.write_text("{}")
    with pytest.raises(InputError, match="not a Jupyter notebook"):
        check(not_a_notebook)


def test_code_the_reader_does_not_know_is_passed_over():
    odd = '''import pandas as pd
from mylib import magic, Thing
data = pd.read_csv("data.csv")
with magic(data) as (a, *b):
    c = [x async for x in a] if False else {**a}
thing = Thing(data).fit(data).transform(data)[::2, ...]
lambda q: q @ data
match data:
    case _:
        pass
'''
    assert check_text(odd) == []


def test_names_say_which_part_a_cut_of_the_table_is():
    by_mask = '''import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
df = pd.read_csv("data.csv")
df[["a", "b"]] = StandardScaler().fit_transform(df[["a", "b"]])
train_df = df[df["year"] < 2020]
test_df = df[df["year"] >= 2020]
model = LogisticRegression().fit(train_df[["a", "b"]], train_df["y"])
print(model.score(test_df[["a", "b"]], test_df["y"]))
'''
    assert [(f.rule, f.line) for f in check_text(by_mask, strict=True)] == [("S1", 5)]

    by_position = by_mask.replace('df[df["year"] < 2020]', "df.iloc[:800]").replace('df[df["year"] >= 2020]', "df.iloc[800:]")
    assert [(f.rule, f.line) for f in check_text(by_position, strict=True)] == [("S1", 5)]

    by_sample = by_mask.replace('df[df["year"] < 2020]', "df.sample(frac=0.8, random_state=0)").replace(
        'df[df["year"] >= 2020]', "df.drop(train_df.index)")
    assert [(f.rule, f.line) for f in check_text(by_sample, strict=True)] == [("S1", 5)]


def test_files_that_come_already_split():
    script = '''import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
features = ["a", "b"]
scaler = StandardScaler().fit({fit_on})
model = LogisticRegression().fit(scaler.transform(train[features]), train["y"])
print(model.score(scaler.transform(test[features]), test["y"]))
'''
    together = script.format(fit_on="pd.concat([train, test])[features]")
    assert [(f.rule, f.line) for f in check_text(together, strict=True)] == [("S1", 7)]
    assert check_text(script.format(fit_on="train[features]"), strict=True) == []
