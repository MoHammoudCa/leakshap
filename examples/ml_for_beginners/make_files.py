"""The author's side: repeat lesson 2 of ML-For-Beginners' classification unit and save what an author would share.

Run from this folder:  python make_files.py

Lesson 1 applied SMOTE to the whole cuisines table and saved data/cleaned_cuisines.csv (published file, kept
here unchanged). Lesson 2 reads it, splits it 70/30 and trains a one-vs-rest logistic regression. This script
does the same, with the split seed fixed to 0 (the lesson gives none) and the model written as
OneVsRestClassifier(LogisticRegression(solver="liblinear")), because current scikit-learn no longer accepts
LogisticRegression(multi_class="ovr"). It writes three files into output/shared/:
- data.csv: the published table, its unnamed first column called row_id;
- split.csv: row_id and train/test;
- predictions.csv: row_id and the predicted cuisine for every test row.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier

HERE = Path(__file__).parent
PUBLISHED = HERE / "data" / "cleaned_cuisines.csv"
SHARED = HERE / "output" / "shared"
SEED = 0           # fixed before the run (WP6 plan v5, section 15); the lesson uses no seed


def main() -> dict:
    data = pd.read_csv(PUBLISHED).rename(columns={"Unnamed: 0": "row_id"})
    features = data.drop(columns=["row_id", "cuisine"])
    labels = data["cuisine"]
    X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.3, random_state=SEED)
    model = OneVsRestClassifier(LogisticRegression(solver="liblinear")).fit(X_train, np.ravel(y_train))
    accuracy = model.score(X_test, y_test)

    SHARED.mkdir(parents=True, exist_ok=True)
    data.to_csv(SHARED / "data.csv", index=False)
    split = pd.Series("train", index=data.index)
    split[X_test.index] = "test"
    pd.DataFrame({"row_id": data["row_id"], "split": split}).to_csv(SHARED / "split.csv", index=False)
    pd.DataFrame({"row_id": data.loc[X_test.index, "row_id"], "prediction": model.predict(X_test)}).to_csv(
        SHARED / "predictions.csv", index=False)
    print(f"Lesson 2 repeated: {len(X_train)} training rows, {len(X_test)} test rows, accuracy {accuracy:.3f} "
          "(the lesson reports 0.80).")
    return {"accuracy": accuracy, "n_test": len(X_test)}


if __name__ == "__main__":
    main()
