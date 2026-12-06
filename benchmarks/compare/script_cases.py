"""Scripts for the script checks: every code-level leak as a leaky script, a clean twin, and "hard clean"
scripts that do the right thing in an unusual way (a pipeline, a helper function, a manual fold loop).

They were written before the rules, and they are kept apart from `codegen.py`, whose 28 scripts the tool
comparison of the paper is built on.

Every script reads `data.csv` (see `example_data`) and ends with a line `score = ...`. A leaky script must get
a finding of its rule; a clean or hard-clean script must get no "found" finding of any rule.

| Rule | Leak |
| --- | --- |
| S1 | preprocessing fitted before the split |
| S2 | feature selection before the split |
| S3 | preprocessing fitted outside cross-validation |
| S4 | resampling before the split or outside the cross-validation pipeline |
| S5 | resampling applied to test rows |
| S6 | features built from statistics of all rows |
| S7 | target encoding computed with the test rows |
| S8 | a transformer fitted again on test rows |
| S9 | model scored on rows it was trained on |
| S10 | no separate test set: the score that chose the model is reported |
| S11 | test set used to choose a model, a setting or a threshold |
| S12 | random split although the rows belong to groups |
| S13 | shuffled split on time-ordered data |
| S14 | the target among the features |
| S15 | an ID column kept as a feature |
| S16 | rows copied or augmented before the split |
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

HEAD = '''import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

data = pd.read_csv("data.csv")
'''
XY = '''X = data.drop(columns=["y", "record_id", "city", "entity", "time"])
y = data["y"]
'''
XY_FILLED = XY + "X = X.fillna(0)\n"
SPLIT = "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)\n"
FIT_SCORE = '''model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
score = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
'''


@dataclass(frozen=True)
class Case:
    rule: str
    name: str
    variant: str            # "leaky", "clean" or "hard" (clean, written in an unusual way)
    text: str
    level: str = "found"    # what a leaky script must get: "found", or "possible" when code alone cannot be sure
    needs: tuple = ()       # optional packages the script imports

    @property
    def leaky(self) -> bool:
        return self.variant == "leaky"


def case(rule, name, variant, body, level="found", needs=()):
    return Case(rule, name, variant, HEAD + body, level, tuple(needs))


CASES = [
    # ---- S1 preprocessing fitted before the split
    case("S1", "scaler_fit_transform", "leaky", XY_FILLED + '''from sklearn.preprocessing import StandardScaler
X_scaled = StandardScaler().fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.25, random_state=0)
''' + FIT_SCORE),
    case("S1", "imputer_fit_then_transform", "leaky", XY + '''from sklearn.impute import SimpleImputer
imputer = SimpleImputer(strategy="median")
imputer.fit(X)
X_filled = imputer.transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_filled, y, test_size=0.25, random_state=0)
''' + FIT_SCORE),
    case("S1", "pca_fitted_on_all_after_split", "leaky", XY_FILLED + SPLIT + '''from sklearn.decomposition import PCA
pca = PCA(n_components=3).fit(X)
X_train = pca.transform(X_train)
X_test = pca.transform(X_test)
''' + FIT_SCORE),
    case("S1", "scaled_columns_assigned_back", "leaky", XY_FILLED + '''from sklearn.preprocessing import MinMaxScaler
columns = ["f0", "f1", "f2"]
X[columns] = MinMaxScaler().fit_transform(X[columns])
''' + SPLIT + FIT_SCORE),
    case("S1", "fitted_on_train_and_test_together", "leaky", XY_FILLED + SPLIT + '''from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
scaler.fit(pd.concat([X_train, X_test]))
X_train = scaler.transform(X_train)
X_test = scaler.transform(X_test)
''' + FIT_SCORE),
    case("S1", "inside_a_helper", "leaky", XY_FILLED + '''from sklearn.preprocessing import StandardScaler


def prepare(frame):
    scaler = StandardScaler()
    return scaler.fit_transform(frame)


X_ready = prepare(X)
X_train, X_test, y_train, y_test = train_test_split(X_ready, y, test_size=0.25, random_state=0)
''' + FIT_SCORE),
    case("S1", "onehot_then_scaler", "leaky", '''from sklearn.preprocessing import StandardScaler
X = pd.get_dummies(data.drop(columns=["y", "record_id", "entity", "time"]), columns=["city"]).fillna(0)
y = data["y"]
X = pd.DataFrame(StandardScaler().fit_transform(X), columns=X.columns)
''' + SPLIT + FIT_SCORE),
    case("S1", "fit_on_train_only", "clean", XY_FILLED + SPLIT + '''from sklearn.preprocessing import StandardScaler
scaler = StandardScaler().fit(X_train)
X_train = scaler.transform(X_train)
X_test = scaler.transform(X_test)
''' + FIT_SCORE),
    case("S1", "fit_transform_train_transform_test", "clean", XY + SPLIT + '''from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
imputer = SimpleImputer()
scaler = StandardScaler()
X_train = scaler.fit_transform(imputer.fit_transform(X_train))
X_test = scaler.transform(imputer.transform(X_test))
''' + FIT_SCORE),
    case("S1", "pipeline_fitted_on_train", "hard", XY + SPLIT + '''from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
model = Pipeline([("impute", SimpleImputer()), ("scale", StandardScaler()), ("model", LogisticRegression(max_iter=1000))])
model.fit(X_train, y_train)
score = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
'''),
    case("S1", "helper_fits_on_train", "hard", XY_FILLED + '''from sklearn.preprocessing import StandardScaler


def prepare(train, test):
    scaler = StandardScaler().fit(train)
    return scaler.transform(train), scaler.transform(test)


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)
X_train, X_test = prepare(X_train, X_test)
''' + FIT_SCORE),
    case("S1", "column_transformer_in_cross_validation", "hard", '''from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
X = data.drop(columns=["y", "record_id", "entity", "time"])
y = data["y"]
numeric = [c for c in X.columns if c != "city"]
prepare = ColumnTransformer([("num", make_pipeline(SimpleImputer(), StandardScaler()), numeric),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), ["city"])])
model = make_pipeline(prepare, LogisticRegression(max_iter=1000))
score = cross_val_score(model, X, y, cv=5, scoring="roc_auc").mean()
'''),
    case("S1", "row_wise_steps_before_split", "hard", XY + '''X = X.fillna(0)
X["ratio"] = X["f0"] / (X["f1"].abs() + 1)
X["f2"] = np.log1p(X["f2"].abs())
X = X.astype(float)
''' + SPLIT + FIT_SCORE),

    # ---- S2 feature selection before the split
    case("S2", "select_k_best", "leaky", XY_FILLED + '''from sklearn.feature_selection import SelectKBest, f_classif
X_selected = SelectKBest(f_classif, k=3).fit_transform(X, y)
X_train, X_test, y_train, y_test = train_test_split(X_selected, y, test_size=0.25, random_state=0)
''' + FIT_SCORE),
    case("S2", "columns_from_get_support", "leaky", XY_FILLED + '''from sklearn.feature_selection import SelectKBest, f_classif
selector = SelectKBest(f_classif, k=3)
selector.fit(X, y)
kept = X.columns[selector.get_support()]
X = X[kept]
''' + SPLIT + FIT_SCORE),
    case("S2", "by_correlation_with_the_target", "leaky", XY_FILLED + '''strength = X.corrwith(y).abs().sort_values(ascending=False)
best = strength.index[:3]
X = X[best]
''' + SPLIT + FIT_SCORE),
    case("S2", "recursive_elimination", "leaky", XY_FILLED + '''from sklearn.feature_selection import RFE
rfe = RFE(LogisticRegression(max_iter=1000), n_features_to_select=3).fit(X, y)
X = rfe.transform(X)
''' + SPLIT + FIT_SCORE),
    case("S2", "selector_fitted_on_train", "clean", XY_FILLED + SPLIT + '''from sklearn.feature_selection import SelectKBest, f_classif
selector = SelectKBest(f_classif, k=3).fit(X_train, y_train)
X_train = selector.transform(X_train)
X_test = selector.transform(X_test)
''' + FIT_SCORE),
    case("S2", "correlation_on_train_only", "hard", XY_FILLED + SPLIT + '''strength = X_train.corrwith(y_train).abs().sort_values(ascending=False)
best = strength.index[:3]
X_train = X_train[best]
X_test = X_test[best]
''' + FIT_SCORE),
    case("S2", "selector_in_a_pipeline", "hard", XY_FILLED + '''from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
model = make_pipeline(SelectKBest(f_classif, k=3), LogisticRegression(max_iter=1000))
score = cross_val_score(model, X, y, cv=5, scoring="roc_auc").mean()
'''),

    # ---- S3 preprocessing fitted outside cross-validation
    case("S3", "scaled_then_cross_validated", "leaky", XY_FILLED + '''from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
X_scaled = StandardScaler().fit_transform(X)
score = cross_val_score(LogisticRegression(max_iter=1000), X_scaled, y, cv=5, scoring="roc_auc").mean()
'''),
    case("S3", "selected_on_train_then_grid_search", "leaky", XY_FILLED + SPLIT + '''from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import GridSearchCV
selector = SelectKBest(f_classif, k=3).fit(X_train, y_train)
X_train = selector.transform(X_train)
X_test = selector.transform(X_test)
search = GridSearchCV(LogisticRegression(max_iter=1000), {"C": [0.1, 1.0, 10.0]}, cv=5, scoring="roc_auc")
search.fit(X_train, y_train)
score = roc_auc_score(y_test, search.predict_proba(X_test)[:, 1])
'''),
    case("S3", "scaled_then_manual_folds", "leaky", XY_FILLED + '''from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
X_scaled = StandardScaler().fit_transform(X)
scores = []
for train_index, test_index in KFold(n_splits=5, shuffle=True, random_state=0).split(X_scaled):
    model = LogisticRegression(max_iter=1000).fit(X_scaled[train_index], y.iloc[train_index])
    scores.append(roc_auc_score(y.iloc[test_index], model.predict_proba(X_scaled[test_index])[:, 1]))
score = np.mean(scores)
'''),
    case("S3", "pipeline_cross_validated", "clean", XY_FILLED + '''from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
score = cross_val_score(model, X, y, cv=5, scoring="roc_auc").mean()
'''),
    case("S3", "grid_search_over_a_pipeline", "hard", XY_FILLED + SPLIT + '''from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
pipeline = Pipeline([("select", SelectKBest(f_classif)), ("model", LogisticRegression(max_iter=1000))])
search = GridSearchCV(pipeline, {"select__k": [2, 3, 4], "model__C": [0.1, 1.0]}, cv=5, scoring="roc_auc")
search.fit(X_train, y_train)
score = roc_auc_score(y_test, search.predict_proba(X_test)[:, 1])
'''),
    case("S3", "manual_folds_fit_inside", "hard", XY_FILLED + '''from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
scores = []
for train_index, test_index in StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(X, y):
    scaler = StandardScaler().fit(X.iloc[train_index])
    model = LogisticRegression(max_iter=1000).fit(scaler.transform(X.iloc[train_index]), y.iloc[train_index])
    probability = model.predict_proba(scaler.transform(X.iloc[test_index]))[:, 1]
    scores.append(roc_auc_score(y.iloc[test_index], probability))
score = np.mean(scores)
'''),

    # ---- S4 resampling before the split or outside the cross-validation pipeline
    case("S4", "smote_before_split", "leaky", XY_FILLED + '''from imblearn.over_sampling import SMOTE
X_res, y_res = SMOTE(random_state=0).fit_resample(X, y)
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.25, random_state=0)
''' + FIT_SCORE, needs=["imblearn"]),
    case("S4", "random_oversampler_object", "leaky", XY_FILLED + '''from imblearn.over_sampling import RandomOverSampler
sampler = RandomOverSampler(random_state=0)
X, y = sampler.fit_resample(X, y)
''' + SPLIT + FIT_SCORE, needs=["imblearn"]),
    case("S4", "smote_on_train_then_cross_validation", "leaky", XY_FILLED + SPLIT + '''from imblearn.over_sampling import SMOTE
from sklearn.model_selection import cross_val_score
X_res, y_res = SMOTE(random_state=0).fit_resample(X_train, y_train)
score = cross_val_score(LogisticRegression(max_iter=1000), X_res, y_res, cv=5, scoring="roc_auc").mean()
''', needs=["imblearn"]),
    case("S4", "smote_on_train_only", "clean", XY_FILLED + SPLIT + '''from imblearn.over_sampling import SMOTE
X_train, y_train = SMOTE(random_state=0).fit_resample(X_train, y_train)
''' + FIT_SCORE, needs=["imblearn"]),
    case("S4", "smote_in_an_imblearn_pipeline", "hard", XY_FILLED + '''from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
model = Pipeline([("smote", SMOTE(random_state=0)), ("model", LogisticRegression(max_iter=1000))])
score = cross_val_score(model, X, y, cv=5, scoring="roc_auc").mean()
''', needs=["imblearn"]),

    # ---- S5 resampling applied to test rows
    case("S5", "test_rows_oversampled", "leaky", XY_FILLED + SPLIT + '''from imblearn.over_sampling import SMOTE
X_train, y_train = SMOTE(random_state=0).fit_resample(X_train, y_train)
X_test, y_test = SMOTE(random_state=0).fit_resample(X_test, y_test)
''' + FIT_SCORE, needs=["imblearn"]),
    case("S5", "test_rows_undersampled", "leaky", XY_FILLED + SPLIT + '''from imblearn.under_sampling import RandomUnderSampler
sampler = RandomUnderSampler(random_state=0)
X_train, y_train = sampler.fit_resample(X_train, y_train)
X_test, y_test = sampler.fit_resample(X_test, y_test)
''' + FIT_SCORE, needs=["imblearn"]),

    # ---- S6 features built from statistics of all rows
    case("S6", "filled_with_the_column_mean", "leaky", XY + '''X = X.fillna(X.mean())
''' + SPLIT + FIT_SCORE),
    case("S6", "standardised_by_hand", "leaky", XY_FILLED + '''X = (X - X.mean()) / X.std()
''' + SPLIT + FIT_SCORE),
    case("S6", "group_average_as_a_feature", "leaky", '''data["f0_by_city"] = data.groupby("city")["f0"].transform("mean")
''' + XY_FILLED + SPLIT + FIT_SCORE),
    case("S6", "quantile_bins", "leaky", XY_FILLED + '''X["f0_bin"] = pd.qcut(X["f0"], 4, labels=False)
''' + SPLIT + FIT_SCORE),
    case("S6", "clipped_at_quantiles", "leaky", XY_FILLED + '''low, high = X.quantile(0.01), X.quantile(0.99)
X = X.clip(low, high, axis=1)
''' + SPLIT + FIT_SCORE),
    case("S6", "mean_from_train_only", "clean", XY + SPLIT + '''means = X_train.mean()
X_train = X_train.fillna(means)
X_test = X_test.fillna(means)
''' + FIT_SCORE),
    case("S6", "group_average_from_train", "hard", '''train, test = train_test_split(data, test_size=0.25, random_state=0)
train, test = train.copy(), test.copy()
by_city = train.groupby("city")["f0"].mean()
train["f0_by_city"] = train["city"].map(by_city)
test["f0_by_city"] = test["city"].map(by_city).fillna(train["f0"].mean())
drop = ["y", "record_id", "city", "entity", "time"]
X_train, y_train = train.drop(columns=drop).fillna(0), train["y"]
X_test, y_test = test.drop(columns=drop).fillna(0), test["y"]
''' + FIT_SCORE),
    case("S6", "constants_and_row_statistics", "hard", XY + '''X = X.fillna(-1)
X["row_mean"] = X.mean(axis=1)
X["row_max"] = X.max(axis=1)
''' + SPLIT + FIT_SCORE),

    # ---- S7 target encoding computed with the test rows
    case("S7", "groupby_transform", "leaky", '''data["city_rate"] = data.groupby("city")["y"].transform("mean")
''' + XY_FILLED + SPLIT + FIT_SCORE),
    case("S7", "mapped_group_means", "leaky", '''rates = data.groupby("city")["y"].mean()
data["city_rate"] = data["city"].map(rates)
''' + XY_FILLED + SPLIT + FIT_SCORE),
    case("S7", "target_encoder_before_split", "leaky", '''from sklearn.preprocessing import TargetEncoder
data["city_rate"] = TargetEncoder(random_state=0).fit_transform(data[["city"]], data["y"])[:, 0]
''' + XY_FILLED + SPLIT + FIT_SCORE),
    case("S7", "rates_from_train_only", "clean", '''train, test = train_test_split(data, test_size=0.25, random_state=0)
train, test = train.copy(), test.copy()
rates = train.groupby("city")["y"].mean()
train["city_rate"] = train["city"].map(rates)
test["city_rate"] = test["city"].map(rates).fillna(train["y"].mean())
drop = ["y", "record_id", "city", "entity", "time"]
X_train, y_train = train.drop(columns=drop).fillna(0), train["y"]
X_test, y_test = test.drop(columns=drop).fillna(0), test["y"]
''' + FIT_SCORE),
    case("S7", "target_encoder_in_a_pipeline", "hard", '''from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import TargetEncoder
X = data.drop(columns=["y", "record_id", "entity", "time"]).fillna(0)
y = data["y"]
''' + SPLIT + '''encode = make_column_transformer((TargetEncoder(random_state=0), ["city"]), remainder="passthrough")
model = make_pipeline(encode, LogisticRegression(max_iter=1000)).fit(X_train, y_train)
score = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
'''),

    # ---- S8 a transformer fitted again on test rows
    case("S8", "fit_transform_on_test", "leaky", XY_FILLED + SPLIT + '''from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.fit_transform(X_test)
''' + FIT_SCORE),
    case("S8", "second_scaler_for_test", "leaky", XY_FILLED + SPLIT + '''from sklearn.preprocessing import StandardScaler
X_train = StandardScaler().fit_transform(X_train)
X_test = StandardScaler().fit_transform(X_test)
''' + FIT_SCORE),
    case("S8", "imputer_fitted_on_test", "leaky", XY + SPLIT + '''from sklearn.impute import SimpleImputer
train_imputer = SimpleImputer().fit(X_train)
test_imputer = SimpleImputer().fit(X_test)
X_train = train_imputer.transform(X_train)
X_test = test_imputer.transform(X_test)
''' + FIT_SCORE),
    case("S8", "test_mean_fills_test", "leaky", XY + SPLIT + '''X_train = X_train.fillna(X_train.mean())
X_test = X_test.fillna(X_test.mean())
''' + FIT_SCORE),

    # ---- S9 model scored on rows it was trained on
    case("S9", "fitted_on_all_rows_then_split", "leaky", XY_FILLED + '''model = LogisticRegression(max_iter=1000).fit(X, y)
''' + SPLIT + '''score = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
'''),
    case("S9", "only_the_training_score", "leaky", XY_FILLED + SPLIT + '''model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
score = roc_auc_score(y_train, model.predict_proba(X_train)[:, 1])
'''),
    case("S9", "refitted_on_everything_before_scoring", "leaky", XY_FILLED + SPLIT + '''model = LogisticRegression(max_iter=1000)
model.fit(pd.concat([X_train, X_test]), pd.concat([y_train, y_test]))
score = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
'''),
    case("S9", "no_split_at_all", "leaky", XY_FILLED + '''model = LogisticRegression(max_iter=1000).fit(X, y)
score = roc_auc_score(y, model.predict_proba(X)[:, 1])
'''),
    case("S9", "train_score_printed_next_to_test", "clean", XY_FILLED + SPLIT + '''model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
train_score = roc_auc_score(y_train, model.predict_proba(X_train)[:, 1])
print("train", train_score)
score = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
'''),
    case("S9", "final_model_refitted_after_scoring", "hard", XY_FILLED + SPLIT + FIT_SCORE + '''final_model = LogisticRegression(max_iter=1000).fit(X, y)
'''),

    # ---- S10 no separate test set
    case("S10", "best_grid_score_reported", "leaky", XY_FILLED + '''from sklearn.model_selection import GridSearchCV
search = GridSearchCV(LogisticRegression(max_iter=1000), {"C": [0.01, 0.1, 1.0, 10.0]}, cv=5, scoring="roc_auc")
search.fit(X, y)
score = search.best_score_
'''),
    case("S10", "best_of_several_models_by_cross_validation", "leaky", XY_FILLED + '''from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier
results = {}
for name, candidate in [("logistic", LogisticRegression(max_iter=1000)), ("tree", DecisionTreeClassifier(random_state=0)),
                        ("forest", RandomForestClassifier(n_estimators=50, random_state=0))]:
    results[name] = cross_val_score(candidate, X, y, cv=5, scoring="roc_auc").mean()
score = max(results.values())
'''),
    case("S10", "grid_search_then_test_score", "clean", XY_FILLED + SPLIT + '''from sklearn.model_selection import GridSearchCV
search = GridSearchCV(LogisticRegression(max_iter=1000), {"C": [0.01, 0.1, 1.0, 10.0]}, cv=5, scoring="roc_auc")
search.fit(X_train, y_train)
score = roc_auc_score(y_test, search.predict_proba(X_test)[:, 1])
'''),
    case("S10", "one_fixed_model_cross_validated", "hard", XY_FILLED + '''from sklearn.model_selection import cross_val_score
score = cross_val_score(LogisticRegression(max_iter=1000), X, y, cv=5, scoring="roc_auc").mean()
'''),

    # ---- S11 test set used to choose
    case("S11", "setting_chosen_on_test", "leaky", XY_FILLED + SPLIT + '''best_score, best_value = None, None
for value in [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]:
    candidate = LogisticRegression(C=value, max_iter=1000).fit(X_train, y_train)
    candidate_score = roc_auc_score(y_test, candidate.predict_proba(X_test)[:, 1])
    if best_score is None or candidate_score > best_score:
        best_score, best_value = candidate_score, value
model = LogisticRegression(C=best_value, max_iter=1000).fit(X_train, y_train)
score = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
'''),
    case("S11", "threshold_chosen_on_test", "leaky", XY_FILLED + SPLIT + '''from sklearn.metrics import f1_score
model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
probability = model.predict_proba(X_test)[:, 1]
scores = {t: f1_score(y_test, probability > t) for t in np.arange(0.1, 0.9, 0.05)}
threshold = max(scores, key=scores.get)
score = f1_score(y_test, probability > threshold)
'''),
    case("S11", "best_model_picked_on_test", "leaky", XY_FILLED + SPLIT + '''from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
scores = {}
for name, candidate in [("logistic", LogisticRegression(max_iter=1000)), ("tree", DecisionTreeClassifier(random_state=0)),
                        ("forest", RandomForestClassifier(n_estimators=50, random_state=0))]:
    candidate.fit(X_train, y_train)
    scores[name] = roc_auc_score(y_test, candidate.predict_proba(X_test)[:, 1])
score = max(scores.values())
'''),
    case("S11", "early_stopping_on_test", "leaky", XY_FILLED + SPLIT + '''from xgboost import XGBClassifier
model = XGBClassifier(n_estimators=500, early_stopping_rounds=20)
model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
score = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
''', needs=["xgboost"]),
    case("S11", "chosen_on_validation_reported_on_test", "clean", XY_FILLED + SPLIT + '''X_part, X_val, y_part, y_val = train_test_split(X_train, y_train, test_size=0.25, random_state=1)
best_score, best_value = None, None
for value in [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]:
    candidate = LogisticRegression(C=value, max_iter=1000).fit(X_part, y_part)
    candidate_score = roc_auc_score(y_val, candidate.predict_proba(X_val)[:, 1])
    if best_score is None or candidate_score > best_score:
        best_score, best_value = candidate_score, value
model = LogisticRegression(C=best_value, max_iter=1000).fit(X_train, y_train)
score = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
'''),
    case("S11", "threshold_chosen_on_validation", "hard", XY_FILLED + SPLIT + '''from sklearn.metrics import f1_score
X_part, X_val, y_part, y_val = train_test_split(X_train, y_train, test_size=0.25, random_state=1)
model = LogisticRegression(max_iter=1000).fit(X_part, y_part)
val_probability = model.predict_proba(X_val)[:, 1]
scores = {t: f1_score(y_val, val_probability > t) for t in np.arange(0.1, 0.9, 0.05)}
threshold = max(scores, key=scores.get)
score = f1_score(y_test, model.predict_proba(X_test)[:, 1] > threshold)
'''),

    # ---- S12 random split although the rows belong to groups
    case("S12", "group_column_dropped_then_random_split", "leaky", '''X = data.drop(columns=["y", "record_id", "city", "time"]).fillna(0)
y = data["y"]
X = X.drop(columns=["entity"])
''' + SPLIT + FIT_SCORE, level="possible"),
    case("S12", "group_shuffle_split", "clean", '''from sklearn.model_selection import GroupShuffleSplit
X = data.drop(columns=["y", "record_id", "city", "time"]).fillna(0)
y = data["y"]
groups = X["entity"]
X = X.drop(columns=["entity"])
splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=0)
train_index, test_index = next(splitter.split(X, y, groups))
X_train, X_test = X.iloc[train_index], X.iloc[test_index]
y_train, y_test = y.iloc[train_index], y.iloc[test_index]
''' + FIT_SCORE),
    case("S12", "group_k_fold", "hard", XY_FILLED + '''from sklearn.model_selection import GroupKFold, cross_val_score
score = cross_val_score(LogisticRegression(max_iter=1000), X, y, groups=data["entity"], cv=GroupKFold(n_splits=5),
                        scoring="roc_auc").mean()
'''),

    # ---- S13 shuffled split on time-ordered data
    case("S13", "lag_features_then_random_split", "leaky", '''data = data.sort_values("time")
data["f0_lag1"] = data["f0"].shift(1)
data["f0_rolling"] = data["f0"].rolling(5).mean()
''' + XY_FILLED + SPLIT + FIT_SCORE),
    case("S13", "time_column_and_random_split", "leaky", '''data["time"] = pd.to_datetime(data["time"], unit="D")
data = data.sort_values("time")
''' + XY_FILLED + SPLIT + FIT_SCORE, level="possible"),
    case("S13", "split_at_a_date", "clean", '''data = data.sort_values("time")
data["f0_lag1"] = data["f0"].shift(1)
train, test = data[data["time"] < 300], data[data["time"] >= 300]
drop = ["y", "record_id", "city", "entity", "time"]
X_train, y_train = train.drop(columns=drop).fillna(0), train["y"]
X_test, y_test = test.drop(columns=drop).fillna(0), test["y"]
''' + FIT_SCORE),
    case("S13", "split_without_shuffling", "hard", '''data = data.sort_values("time")
data["f0_lag1"] = data["f0"].shift(1)
''' + XY_FILLED + '''X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, shuffle=False)
''' + FIT_SCORE),
    case("S13", "time_series_split", "hard", '''from sklearn.model_selection import TimeSeriesSplit, cross_val_score
data = data.sort_values("time")
data["f0_lag1"] = data["f0"].shift(1)
''' + XY_FILLED + '''score = cross_val_score(LogisticRegression(max_iter=1000), X, y, cv=TimeSeriesSplit(n_splits=5),
                        scoring="roc_auc").mean()
'''),

    # ---- S14 the target among the features
    case("S14", "target_not_dropped", "leaky", '''X = data.drop(columns=["record_id", "city", "entity", "time"]).fillna(0)
y = data["y"]
''' + SPLIT + FIT_SCORE),
    case("S14", "column_computed_from_the_target", "leaky", '''data["risk"] = data["y"] * 0.8 + 0.1
''' + XY_FILLED + SPLIT + FIT_SCORE),

    # ---- S15 an ID column kept as a feature
    case("S15", "record_id_kept", "leaky", '''X = data.drop(columns=["y", "city", "entity", "time"]).fillna(0)
y = data["y"]
''' + SPLIT + FIT_SCORE, level="possible"),
    case("S15", "index_turned_into_a_feature", "leaky", '''X = data.drop(columns=["y", "record_id", "city", "entity", "time"]).fillna(0).reset_index()
y = data["y"]
''' + SPLIT + FIT_SCORE, level="possible"),

    # ---- S16 rows copied or augmented before the split
    case("S16", "minority_rows_appended", "leaky", '''data = pd.concat([data, data[data["y"] == 1]], ignore_index=True)
''' + XY_FILLED + SPLIT + FIT_SCORE),
    case("S16", "sampled_with_replacement", "leaky", '''minority = data[data["y"] == 1]
extra = minority.sample(n=len(data) - 2 * len(minority), replace=True, random_state=0)
data = pd.concat([data, extra], ignore_index=True)
''' + XY_FILLED + SPLIT + FIT_SCORE),
    case("S16", "sklearn_resample", "leaky", '''from sklearn.utils import resample
minority = data[data["y"] == 1]
majority = data[data["y"] == 0]
upsampled = resample(minority, replace=True, n_samples=len(majority), random_state=0)
data = pd.concat([majority, upsampled], ignore_index=True)
''' + XY_FILLED + SPLIT + FIT_SCORE),
    case("S16", "noisy_copies_added", "leaky", XY_FILLED + '''noisy = X + np.random.default_rng(0).normal(0, 0.01, X.shape)
X = pd.concat([X, noisy], ignore_index=True)
y = pd.concat([y, y], ignore_index=True)
''' + SPLIT + FIT_SCORE),
    case("S16", "upsampled_after_the_split", "clean", '''train, test = train_test_split(data, test_size=0.25, random_state=0)
minority = train[train["y"] == 1]
train = pd.concat([train, minority.sample(n=len(minority), replace=True, random_state=0)], ignore_index=True)
drop = ["y", "record_id", "city", "entity", "time"]
X_train, y_train = train.drop(columns=drop).fillna(0), train["y"]
X_test, y_test = test.drop(columns=drop).fillna(0), test["y"]
''' + FIT_SCORE),
    case("S16", "rows_shuffled_before_the_split", "hard", '''data = data.sample(frac=1, random_state=0).reset_index(drop=True)
data = data.drop_duplicates()
''' + XY_FILLED + SPLIT + FIT_SCORE),
    # ---- habits of real notebooks (added after the first run on outside code, 6 December 2026)
    case("S1", "table_named_train_split_later", "leaky", '''from sklearn.preprocessing import StandardScaler
train = data[data["f0"].notna()]
features = train.drop(columns=["y", "record_id", "city", "entity", "time"]).fillna(0)
labels = train["y"]
features = StandardScaler().fit_transform(features)
X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.25, random_state=0)
''' + FIT_SCORE),
    case("S1", "labelled_part_cut_by_position_then_split", "leaky", '''from sklearn.preprocessing import StandardScaler
labelled = data.iloc[:450]
unlabelled = data.iloc[450:]
X = labelled.drop(columns=["y", "record_id", "city", "entity", "time"]).fillna(0)
y = labelled["y"]
scaler = StandardScaler()
scaler.fit(X)
X = scaler.transform(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)
''' + FIT_SCORE),
    case("S1", "scaler_inside_apply", "leaky", XY_FILLED + '''from sklearn.preprocessing import MinMaxScaler


def rescale(column):
    return MinMaxScaler().fit_transform(column.to_frame()).ravel()


X = X.apply(rescale)
''' + SPLIT + FIT_SCORE),
    case("S1", "scale_function_after_fit_and_transform", "leaky", XY_FILLED + '''from sklearn import preprocessing
from sklearn.decomposition import PCA
pca = PCA(n_components=4)
pca.fit(X)
reduced = pca.transform(X)
X = preprocessing.scale(reduced)
''' + SPLIT + FIT_SCORE),
    case("S1", "scale_function_before_the_split", "leaky", XY_FILLED + '''from sklearn import preprocessing
X = preprocessing.scale(X)
''' + SPLIT + FIT_SCORE),
    case("S1", "validation_cut_from_scaled_training_rows", "hard", XY_FILLED + SPLIT + '''from sklearn.preprocessing import StandardScaler
scaler = StandardScaler().fit(X_train)
X_train = scaler.transform(X_train)
X_test = scaler.transform(X_test)
X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=0)
best = None
for c in (0.1, 1.0, 10.0):
    candidate = LogisticRegression(C=c, max_iter=1000).fit(X_fit, y_fit)
    auc = roc_auc_score(y_val, candidate.predict_proba(X_val)[:, 1])
    if best is None or auc > best[0]:
        best = (auc, candidate)
model = best[1]
score = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
'''),
    case("S3", "reduced_once_then_folds_over_the_target", "leaky", XY_FILLED + SPLIT + '''from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
reduced = PCA(n_components=4).fit_transform(X_train)
labels = y_train.to_numpy()
scores = []
for train_index, test_index in StratifiedKFold(n_splits=4, shuffle=True, random_state=0).split(labels, labels):
    model = LogisticRegression(max_iter=1000).fit(reduced[train_index], labels[train_index])
    scores.append(roc_auc_score(labels[test_index], model.predict_proba(reduced[test_index])[:, 1]))
score = float(np.mean(scores))
'''),
    case("S6", "column_filled_through_attribute", "leaky", '''data.f1 = data.f1.fillna(data.f1.mean())
''' + XY + SPLIT + FIT_SCORE),
    case("S6", "filled_in_place_with_numpy_mean", "leaky", '''data.fillna(np.mean(data["f1"]), inplace=True)
''' + XY + SPLIT + FIT_SCORE),
    case("S6", "standardised_inside_apply", "leaky", XY_FILLED + '''X = X.apply(lambda column: (column - column.mean()) / column.std())
''' + SPLIT + FIT_SCORE),
    case("S6", "standardised_in_a_helper_behind_a_flag", "leaky", XY_FILLED + '''def prepare(table, standardise=False):
    if standardise:
        out = (table - table.mean()) / table.std()
    else:
        out = table
    return out


X = prepare(X, standardise=True)
''' + SPLIT + FIT_SCORE),
    case("S6", "row_mean_with_apply", "hard", XY_FILLED + '''X["row_mean"] = X.apply(lambda row: row.mean(), axis=1)
''' + SPLIT + FIT_SCORE),
]

RULES = sorted({c.rule for c in CASES}, key=lambda r: int(r[1:]))


def cases(rule: str | None = None, variant: str | None = None) -> list[Case]:
    return [c for c in CASES if (rule is None or c.rule == rule) and (variant is None or c.variant == variant)]


def example_data(n: int = 600, seed: int = 0) -> pd.DataFrame:
    """A small table every script can run on: six numeric features (one with gaps), a category, an entity,
    a time and a 0/1 target that one row in four has."""
    rng = np.random.default_rng(seed)
    y = (rng.uniform(size=n) < 0.25).astype(int)
    data = pd.DataFrame({f"f{i}": rng.normal(size=n) + (0.6 * y if i < 3 else 0) for i in range(6)})
    data.loc[rng.uniform(size=n) < 0.1, "f1"] = np.nan
    data.insert(0, "record_id", np.arange(n))
    data["city"] = [f"c{k}" for k in rng.integers(0, 12, n)]
    data["entity"] = rng.integers(0, n // 5, n)
    data["time"] = np.sort(rng.integers(0, 400, n))
    data["y"] = y
    return data
