import numpy as np
import pandas as pd
import pytest

from leakdeflator.core.errors import InputError
from leakdeflator.io.loaders import load_data, load_predictions, parse_split, read_table


def _data(n=100, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "uid": [f"u{i:03d}" for i in range(n)],
        "x": rng.normal(size=n),
        "y": rng.integers(0, 2, n),
    })


def test_read_table_csv_semicolon(tmp_path):
    path = tmp_path / "d.csv"
    path.write_text("a;b\n1;2\n3;4\n")
    assert list(read_table(path).columns) == ["a", "b"]


def test_read_table_errors(tmp_path):
    with pytest.raises(InputError, match="not found"):
        read_table(tmp_path / "missing.csv")
    bad = tmp_path / "d.json"
    bad.write_text("{}")
    with pytest.raises(InputError, match="Unsupported"):
        read_table(bad)


def test_split_from_column_and_labels():
    data = _data().assign(part=["train"] * 60 + ["Test"] * 30 + ["validation"] * 10)
    train, test = parse_split(data, "part")
    assert len(train) == 60 and len(test) == 30
    train2, test2 = parse_split(data, data["part"].tolist())
    assert np.array_equal(train, train2) and np.array_equal(test, test2)


def test_split_file_by_id_and_by_position(tmp_path):
    data = _data()
    by_id = tmp_path / "split.csv"
    pd.DataFrame({"row_id": data["uid"], "split": ["train"] * 70 + ["test"] * 30}).to_csv(by_id, index=False)
    train, test = parse_split(data, by_id, id_col="uid")
    assert list(test) == list(range(70, 100))

    by_pos = tmp_path / "split_pos.csv"
    pd.DataFrame({"row_id": range(100), "Split": ["test"] * 40 + ["train"] * 60}).to_csv(by_pos, index=False)
    train, test = parse_split(data, by_pos)
    assert list(test) == list(range(40))


@pytest.mark.parametrize(
    ("frame", "message"),
    [
        (pd.DataFrame({"row_id": ["nope"], "split": ["train"]}), "do not match"),
        (pd.DataFrame({"row_id": ["u001", "u001"], "split": ["train", "test"]}), "more than once"),
        (pd.DataFrame({"row_id": ["u001"], "split": ["train"]}), "no test rows"),
        (pd.DataFrame({"id": ["u001"], "split": ["train"]}), "needs a 'row_id' column"),
    ],
)
def test_split_errors(frame, message):
    with pytest.raises(InputError, match=message):
        parse_split(_data(), frame, id_col="uid")


def test_load_data_drops_missing_targets_with_warning():
    data = _data().astype({"y": float})
    data.loc[[1, 2, 80], "y"] = np.nan
    loaded = load_data(data, ["train"] * 60 + ["test"] * 40, target="y")
    assert len(loaded.state.train_idx) == 58 and len(loaded.state.test_idx) == 39
    assert "3 rows" in loaded.warnings[0]


def test_load_data_checks():
    with pytest.raises(InputError, match="target column 'nope'"):
        load_data(_data(), ["train"] * 100, target="nope")
    with pytest.raises(InputError, match="at least 30"):
        load_data(_data(), ["train"] * 90 + ["test"] * 10, target="y")
    flat = _data().assign(y=1)
    with pytest.raises(InputError, match="single value"):
        load_data(flat, ["train"] * 60 + ["test"] * 40, target="y")


def test_split_column_is_not_a_feature():
    data = _data().assign(part=["train"] * 60 + ["test"] * 40)
    state = load_data(data, "part", target="y", id_col="uid").state
    assert state.feature_columns == ["x"]


def test_load_predictions_binary_with_score():
    data = _data()
    state = load_data(data, ["train"] * 60 + ["test"] * 40, target="y", id_col="uid").state
    preds = pd.DataFrame({"row_id": data["uid"][::-1], "prediction": data["y"][::-1], "score": 0.7})
    ps = load_predictions(preds, state, "binary")
    assert list(ps.rows) == list(range(60, 100))
    assert list(ps.classes) == [0, 1] and ps.proba.shape == (40, 2)
    assert np.array_equal(ps.values, data["y"].to_numpy()[60:])


def test_load_predictions_errors():
    data = _data()
    state = load_data(data, ["train"] * 60 + ["test"] * 40, target="y", id_col="uid").state
    partial = pd.DataFrame({"row_id": data["uid"][60:90], "prediction": 1})
    with pytest.raises(InputError, match="10 test rows have no prediction"):
        load_predictions(partial, state, "binary")
    bad_score = pd.DataFrame({"row_id": data["uid"], "prediction": 1, "score": 3.0})
    with pytest.raises(InputError, match="between 0 and 1"):
        load_predictions(bad_score, state, "binary")


def test_load_predictions_regression_and_labels_only():
    data = _data().assign(y=np.linspace(0, 1, 100))
    state = load_data(data, ["train"] * 60 + ["test"] * 40, target="y").state
    ps = load_predictions(pd.DataFrame({"row_id": range(100), "prediction": 0.5}), state, "regression")
    assert np.allclose(ps.values, 0.5)
