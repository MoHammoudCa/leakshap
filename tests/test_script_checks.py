"""The script checks: reading code for the leaks that leave no trace in the data."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from compare.script_cases import CASES, cases, example_data  # noqa: E402

from leakdeflator.core.errors import InputError  # noqa: E402
from leakdeflator import Audit  # noqa: E402
from leakdeflator.script import LEAKS, check, check_text, link, only_in_the_data, read  # noqa: E402

BUILT = set(LEAKS)


def case_id(case) -> str:
    return f"{case.rule}-{case.variant}-{case.name}"


def found(text: str) -> list:
    return [f for f in check_text(text, strict=True) if f.level == "found"]


COLUMNS = ["record_id", "f0", "f1", "f2", "f3", "f4", "f5", "city", "entity", "time", "y"]


@pytest.mark.parametrize("case", [c for c in CASES if c.leaky and c.level == "possible"], ids=case_id)
def test_what_code_alone_cannot_settle_is_possible_not_found(case):
    findings = check_text(case.text, columns=COLUMNS, target="y", strict=True)
    assert [f.level for f in findings if f.rule == case.rule] == ["possible"]
    assert not [f for f in findings if f.level == "found"]


@pytest.mark.parametrize("case", [c for c in CASES if c.leaky and c.rule in BUILT and c.level == "found"], ids=case_id)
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


def test_all_sixteen_rules_exist():
    assert BUILT == {f"S{i}" for i in range(1, 17)}


def test_the_scripts_of_the_paper_comparison():
    """The 28 scripts of the tool comparison were written before this check existed, for other tools."""
    from compare import codegen

    rule = {"oversampling_code": "S4", "preprocessing_code": "S1", "selection_code": "S2", "multi_test_code": "S11",
            "split_groups_code": "S12", "split_time_code": "S13"}
    in_code_only = ("preprocessing_code", "selection_code", "multi_test_code")
    seen = 0
    for script in codegen.all_scripts():
        findings = check_text(script.text, strict=True)
        certain = {f.rule for f in findings if f.level == "found"}
        if script.variant == "clean" or script.scenario == "duplicates_code":     # copies are in the data, not the code
            assert certain == set(), script.name
        elif script.scenario in ("split_groups_code", "split_time_code"):
            assert rule[script.scenario] in {f.rule for f in findings if f.level == "possible"}, script.name
        else:
            assert certain == {rule[script.scenario]}, script.name
            seen += script.scenario in in_code_only
    assert seen == 9      # the nine code-only cases: 0 of 9 before this check, 9 of 9 for Yang et al.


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

    by_position = by_mask.replace('df[df["year"] < 2020]', "df.iloc[:800]").replace(
        'df[df["year"] >= 2020]', "df.iloc[800:]")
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


# ---- what the audit knows about the data file

def test_the_data_columns_show_an_identifier_or_the_target_left_in():
    kept = '''import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
df = pd.read_csv("patients.csv")
labels = df["outcome"].to_numpy()
train, test, labels_train, labels_test = train_test_split(df, labels, random_state=0)
forest = RandomForestClassifier().fit(train, labels_train)
print(forest.score(test, labels_test))
'''
    assert [f.rule for f in check_text(kept, strict=True)] == ["S14"]       # the code shows where the target comes from
    with_columns = check_text(kept, columns=["patient_id", "age", "outcome"], target="outcome", strict=True)
    assert {(f.rule, f.level, f.column) for f in with_columns} == {("S14", "found", "outcome"),
                                                                    ("S15", "possible", "patient_id")}
    removed = kept.replace('df = pd.read_csv("patients.csv")',
                           'df = pd.read_csv("patients.csv")\ny_all = df.pop("outcome")\ndel df["patient_id"]').replace(
        'labels = df["outcome"].to_numpy()', "labels = y_all.to_numpy()")
    after = check_text(removed, columns=["patient_id", "age", "outcome"], target="outcome", strict=True)
    # both are out of the features now; what is left is the question whether a patient has several rows
    assert [(f.rule, f.level, f.column) for f in after] == [("S12", "possible", "patient_id")]


# ---- code findings joined with the data audit

def audit_of(data, seed=7):
    import numpy as np
    data = data.copy()
    data["split"] = np.where(np.random.default_rng(seed).uniform(size=len(data)) < 0.75, "train", "test")
    audit = Audit.from_files(data, split="split", target="y", seed=0)
    audit.detect()
    return audit


def one(rule, name):
    (case,) = [c for c in cases(rule) if c.name == name]
    return [f for f in check_text(case.text, columns=COLUMNS, target="y", strict=True) if f.rule == rule]


def test_a_leak_only_the_code_shows_is_marked_so():
    audit = audit_of(example_data())
    (linked,) = link(one("S1", "scaler_fit_transform"), audit)
    assert linked.evidence == "code only" and linked.finding.level == "found"
    assert "looks the same" in linked.note


def test_the_data_settles_whether_a_column_is_a_group():
    suspicion = one("S12", "group_column_dropped_then_random_split")
    assert [f.level for f in suspicion] == ["possible"]

    data = example_data()                       # five rows per entity, split at random: on both sides
    (linked,) = link(suspicion, audit_of(data))
    assert linked.finding.level == "found" and linked.evidence == "code and data"
    assert "values of 'entity' have rows on both sides" in linked.note

    data["entity"] = range(len(data))           # one row per entity: nothing to keep together
    assert link(suspicion, audit_of(data)) == []


def test_code_and_data_agree_on_a_target_encoding():
    import numpy as np
    data = example_data(n=900)
    data["city"] = [f"c{k}" for k in np.random.default_rng(3).integers(0, 250, len(data))]   # few rows per city
    data["city_rate"] = data.groupby("city")["y"].transform("mean")
    audit = audit_of(data)
    assert audit.findings["target_encoding"].detected

    (linked,) = link(one("S7", "groupby_transform"), audit)
    assert linked.evidence == "code and data" and linked.data_leaks == ("target_encoding",)
    assert "target_encoding" in only_in_the_data([], audit)          # with no script line, the data stands alone
    assert "target_encoding" not in only_in_the_data([linked.finding], audit)

    before_encoding = audit_of(example_data())                                  # the file as it was before that step
    (linked,) = link(one("S7", "groupby_transform"), before_encoding)
    assert linked.evidence == "code, not seen in the data" and linked.finding.level == "found"


def test_an_identifier_kept_as_a_feature_is_found_when_the_data_agrees():
    suspicion = one("S15", "record_id_kept")
    assert [(f.level, f.column) for f in suspicion] == [("possible", "record_id")]

    data = example_data()
    (linked,) = link(suspicion, audit_of(data))          # numbered at random: stays a suspicion
    assert linked.finding.level == "possible" and linked.evidence == "code, not seen in the data"

    data = data.sort_values("y").assign(record_id=range(len(data)))
    data = data.sample(frac=1, random_state=0).reset_index(drop=True)
    audit = audit_of(data)                               # numbered in the order of the outcome
    assert audit.findings["id_leakage"].details["flagged"] == ["record_id"]
    (linked,) = link(suspicion, audit)
    assert linked.finding.level == "found" and linked.data_leaks == ("id_leakage",)


# ---- habits of real notebooks (found on Yang et al.'s test files; these are written by us, in that habit)

def rules_found(text: str) -> set[str]:
    return {f.rule for f in check_text(text, strict=True) if f.level == "found"}


def test_joined_train_and_test_files_with_no_score_at_all():
    """A competition script: both files joined, gaps filled from the joined table, cut back, and only predicted."""
    text = """
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
train = pd.read_csv("../input/train.csv")
test = pd.read_csv("../input/test.csv")
both = pd.concat([train, test], sort=False)
both["fare"].fillna(np.mean(both["fare"]), inplace=True)
middle = both["age"].mean()
spread = both["age"].std()
both["age"].fillna(np.random.randint(middle - spread, middle + spread), inplace=True)
train = both[:len(train)]
test = both[len(train):]
y_train = train["survived"]
X_train = train.drop("survived", axis=1)
X_test = test.drop("survived", axis=1)
model = LogisticRegression().fit(X_train, y_train)
predicted = model.predict(X_test)
"""
    found = [f for f in check_text(text, strict=True) if f.rule == "S6" and f.level == "found"]
    assert {f.line for f in found} >= {8, 9}


def test_a_fold_object_of_the_old_kind_is_followed():
    """Before scikit-learn 0.18 a fold object took the labels and was looped over directly."""
    text = """
from sklearn.cross_validation import StratifiedKFold, train_test_split
from sklearn.decomposition import PCA
from sklearn.linear_model import SGDClassifier
X_train, X_test, y_train, y_test = train_test_split(X, y)
folds = StratifiedKFold(y=y_train, n_folds=4, shuffle=True)
reduced = PCA(n_components=5).fit_transform(X_train)
for k, (train_index, cv_index) in enumerate(folds):
    model = SGDClassifier().fit(reduced[train_index], y_train[train_index])
    print(model.score(reduced[cv_index], y_train[cv_index]))
"""
    assert "S3" in rules_found(text)


def test_a_fold_loop_with_the_step_inside_stays_clean():
    text = """
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.decomposition import PCA
from sklearn.linear_model import SGDClassifier
X_train, X_test, y_train, y_test = train_test_split(X, y)
for train_index, cv_index in StratifiedKFold(4).split(y_train, y_train):
    pca = PCA(n_components=5).fit(X_train[train_index])
    model = SGDClassifier().fit(pca.transform(X_train[train_index]), y_train[train_index])
    print(model.score(pca.transform(X_train[cv_index]), y_train[cv_index]))
"""
    assert rules_found(text) == set()


def test_a_statistic_of_all_rows_inside_a_lambda():
    text = """
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
data = pd.read_csv("data.csv")
data["high"] = data["income"].apply(lambda value: 1 if value > data["income"].mean() else 0)
X = data.drop(columns=["y"])
X_train, X_test, y_train, y_test = train_test_split(X, data["y"])
print(LogisticRegression().fit(X_train, y_train).score(X_test, y_test))
"""
    assert "S6" in rules_found(text)


def test_a_training_file_scaled_and_split_with_a_scored_test_file_is_left_alone():
    """The validation part saw the scaler, but the reported score is on a test file that did not."""
    text = """
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
scaler = StandardScaler().fit(train.drop(columns=["y"]))
X = scaler.transform(train.drop(columns=["y"]))
X_fit, X_val, y_fit, y_val = train_test_split(X, train["y"])
model = LogisticRegression().fit(X_fit, y_fit)
print(model.score(X_val, y_val))
print(model.score(scaler.transform(test.drop(columns=["y"])), test["y"]))
"""
    assert rules_found(text) == set()


def test_the_same_training_file_with_no_other_score_is_a_leak():
    text = """
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
train = pd.read_csv("train.csv")
scaler = StandardScaler().fit(train.drop(columns=["y"]))
X = scaler.transform(train.drop(columns=["y"]))
X_fit, X_val, y_fit, y_val = train_test_split(X, train["y"])
model = LogisticRegression().fit(X_fit, y_fit)
print(model.score(X_val, y_val))
"""
    assert rules_found(text) == {"S1"}


def test_a_table_rebuilt_column_by_column_is_still_the_table():
    text = """
import pandas as pd
from sklearn import preprocessing
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
data = pd.read_csv("data.csv")
def encode(table):
    out = pd.DataFrame(index=table.index)
    for name, column in table.items():
        if column.dtype == object:
            column = pd.get_dummies(column, prefix=name)
        out = out.join(column)
    return out
X = encode(data.drop(columns=["y"]))
X = preprocessing.scale(X)
X_train, X_test, y_train, y_test = train_test_split(X, data["y"])
print(LogisticRegression().fit(X_train, y_train).score(X_test, y_test))
"""
    assert rules_found(text) == {"S1"}


def test_a_list_of_rows_is_still_the_table_and_a_slice_of_a_row_is_no_split():
    text = """
import numpy as np
from sklearn import preprocessing
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
rows = np.loadtxt("data.csv", delimiter=",")
target = [int(row[0]) for row in rows]
rows = [row[1:] for row in rows]
X = preprocessing.scale(rows)
X_train, X_test, y_train, y_test = train_test_split(X, target)
print(LogisticRegression().fit(X_train, y_train).score(X_test, y_test))
"""
    findings = check_text(text, strict=True)
    assert {f.rule for f in findings if f.level == "found"} == {"S1"}
    assert not [f for f in findings if f.rule == "S13"]       # row[1:] did not count as a cut by position


# ---- a notebook with a cell that is not Python, and steps that learn only the names of categories

def write_notebook(path, cells) -> None:
    path.write_text(json.dumps({"cells": [{"cell_type": "code", "source": c} for c in cells], "nbformat": 4}))


LEAKY_CELLS = ["import pandas as pd\nfrom sklearn.linear_model import LogisticRegression\n"
               "from sklearn.model_selection import train_test_split\nfrom sklearn.preprocessing import StandardScaler\n"
               "data = pd.read_csv('data.csv')\nX, y = data.drop(columns=['y']), data['y']",
               "X = StandardScaler().fit_transform(X)\nX_train, X_test, y_train, y_test = train_test_split(X, y)",
               "print(LogisticRegression().fit(X_train, y_train).score(X_test, y_test))"]


def test_a_cell_that_is_not_python_is_skipped_and_the_rest_is_read(tmp_path):
    notebook = tmp_path / "work.ipynb"
    write_notebook(notebook, [LEAKY_CELLS[0], "%%bash\nls -la | head", LEAKY_CELLS[1], "df.head(\n", LEAKY_CELLS[2]])
    source = read(notebook)
    assert source.skipped == [2, 4]
    (found,) = check(notebook)
    assert found.rule == "S1" and source.where(found.line) == "cell 3, line 1"     # the numbering stays the notebook's


def test_a_cell_that_was_pasted_with_an_indent_is_still_read(tmp_path):
    notebook = tmp_path / "work.ipynb"
    indented = "\n".join("    " + line for line in LEAKY_CELLS[1].splitlines())
    write_notebook(notebook, [LEAKY_CELLS[0], indented, LEAKY_CELLS[2]])
    assert read(notebook).skipped == []
    assert [f.rule for f in check(notebook)] == ["S1"]


def test_a_notebook_with_no_readable_cell_is_an_error(tmp_path):
    notebook = tmp_path / "work.ipynb"
    write_notebook(notebook, ["this is ! not python", "neither ( is this"])
    with pytest.raises(InputError, match="No code cell"):
        read(notebook)


def test_a_python_file_with_an_error_is_still_refused(tmp_path):
    script = tmp_path / "work.py"
    script.write_text("x = (1,\n")
    with pytest.raises(InputError, match="not valid Python"):
        check(script)


def test_an_audit_says_which_cells_it_skipped(tmp_path):
    data = example_data()
    data["split"] = ["train"] * 450 + ["test"] * 150
    data.to_csv(tmp_path / "data.csv", index=False)
    write_notebook(tmp_path / "work.ipynb", [LEAKY_CELLS[0], "!pip install something\nthis line is not python",
                                             LEAKY_CELLS[1], LEAKY_CELLS[2]])
    audit = Audit.from_files(tmp_path / "data.csv", split="split", target="y", script=tmp_path / "work.ipynb")
    audit.detect()
    result = audit.quantify(n_boot=0, n_repeats=0, measure_script=False)
    assert result.script["skipped_cells"] == [2]
    assert "Cell 2 is not valid Python and was skipped." in result.summary()
    assert any(f["rule"] == "S1" for f in result.script["findings"])


ENCODED = """
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import {encoder}
data = pd.read_csv("data.csv")
data["city"] = {encoder}().fit_transform(data[["city"]])
X_train, X_test, y_train, y_test = train_test_split(data.drop(columns=["y"]), data["y"])
print(LogisticRegression().fit(X_train, y_train).score(X_test, y_test))
"""


@pytest.mark.parametrize("encoder", ["LabelEncoder", "OrdinalEncoder", "OneHotEncoder"])
def test_a_step_that_learns_only_category_names_is_possible_not_found(encoder):
    (found,) = [f for f in check_text(ENCODED.format(encoder=encoder), strict=True) if f.rule == "S1"]
    assert found.level == "possible"
    assert "only the names of the categories" in found.message


def test_a_scaler_is_still_found():
    (found,) = [f for f in check_text(ENCODED.format(encoder="StandardScaler"), strict=True) if f.rule == "S1"]
    assert found.level == "found"


# ---- scoring the reader did not see: networks, and accuracy worked out by hand

NETWORK = """
from keras.callbacks import EarlyStopping
from keras.datasets import mnist
from keras.layers import Dense
from keras.models import Sequential
(x_train, y_train), (x_test, y_test) = mnist.load_data()
model = Sequential()
model.add(Dense(10, activation="softmax"))
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(x_train, y_train, epochs=20, validation_data=(x_test, y_test){callbacks})
print(model.evaluate(x_test, y_test))
"""


def test_test_rows_given_to_a_network_as_validation_data():
    (watched,) = [f for f in check_text(NETWORK.format(callbacks=""), strict=True) if f.rule == "S11"]
    assert watched.level == "possible" and "validation_data" in watched.message
    stopping = NETWORK.format(callbacks=", callbacks=[EarlyStopping(patience=2)]")
    (decides,) = [f for f in check_text(stopping, strict=True) if f.rule == "S11"]
    assert decides.level == "found" and decides.line == watched.line


def test_a_validation_part_of_the_training_rows_is_fine_for_a_network():
    text = NETWORK.format(callbacks="").replace("validation_data=(x_test, y_test)", "validation_split=0.2")
    assert not [f for f in check_text(text, strict=True) if f.rule == "S11"]


def test_accuracy_worked_out_by_hand_is_a_score():
    text = """
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
data = pd.read_csv("data.csv")
X_train, X_test, y_train, y_test = train_test_split(data.drop(columns=["y"]), data["y"])
best = 0
for k in range(1, 30):
    predicted = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train).predict(X_test)
    accuracy = np.mean(predicted == y_test)
    best = max(best, accuracy)
print(best)
"""
    assert rules_found(text) == {"S11"}


def test_a_single_score_worked_out_by_hand_is_no_leak():
    text = """
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
data = pd.read_csv("data.csv")
X_train, X_test, y_train, y_test = train_test_split(data.drop(columns=["y"]), data["y"])
predicted = KNeighborsClassifier().fit(X_train, y_train).predict(X_test)
print((predicted == y_test).mean())
"""
    assert check_text(text, strict=True) == []
