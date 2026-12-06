"""Follow the data through a script without running it.

One pass over the code gives every variable a role: all rows, training rows, test rows or validation rows.
Roles start at a split and follow assignments, slices and calls. Next to the role, a table carries what was
*learned* into it: a fitted transformer, a selection, a resampling, a statistic of many rows. A leak is then
easy to state: something learned from rows that include test rows ends up in the data a model is trained or
scored on. The rules in `rules.py` read the events collected here.

The reading is deliberately forgiving. Code it does not understand is passed over, never an error.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field, replace

ALL, TRAIN, TEST, VAL, UNKNOWN = "all", "train", "test", "val", "unknown"
HELD_OUT = (TEST, VAL)

# pandas and numpy reductions over rows; with axis=1 they work inside a row and learn nothing
STATISTICS = {"mean", "median", "std", "var", "min", "max", "mode", "quantile", "sum", "count", "describe",
              "value_counts", "corr", "corrwith", "cov", "nunique", "skew", "kurt", "sem", "idxmax", "idxmin",
              "nanmean", "nanmedian", "nanstd", "nanvar", "nanmin", "nanmax", "percentile", "nanpercentile",
              "nanquantile", "average", "ptp"}
# methods whose arguments end up in the values of the table
TAKES_VALUES = {"fillna", "clip", "sub", "subtract", "div", "divide", "truediv", "mul", "multiply", "add", "map",
                "replace", "where", "mask", "merge", "join", "assign", "combine_first", "floordiv", "mod", "pow",
                "rsub", "rdiv", "rtruediv", "radd", "rmul", "update", "isin", "between", "gt", "lt", "ge", "le"}
WINDOWS = {"shift", "rolling", "expanding", "diff", "ewm", "pct_change", "cumsum", "cummax", "cummin", "cumprod"}
READERS = {"read_csv", "read_excel", "read_parquet", "read_table", "read_json", "read_feather", "read_pickle",
           "read_sql", "read_hdf", "read_stata", "read_sas", "load", "loadtxt", "genfromtxt"}
JOINERS = {"concat", "concatenate", "vstack", "hstack", "column_stack", "append", "merge", "row_stack"}
PREDICTS = {"predict", "predict_proba", "decision_function", "predict_log_proba", "predict_classes"}
CROSS_VALIDATION = {"cross_val_score", "cross_validate", "cross_val_predict", "learning_curve", "validation_curve",
                    "permutation_test_score"}
TARGET_ENCODERS = {"TargetEncoder", "MEstimateEncoder", "LeaveOneOutEncoder", "CatBoostEncoder", "WOEEncoder",
                   "JamesSteinEncoder", "GLMMEncoder", "MeanEncoder", "QuantileEncoder"}
TRANSFORMER_MODULES = ("preprocessing", "impute", "decomposition", "feature_extraction", "manifold",
                       "kernel_approximation", "random_projection", "compose", "category_encoders",
                       "feature_engine")
MODEL_LIBRARIES = ("sklearn", "xgboost", "lightgbm", "catboost", "imblearn", "statsmodels")
GROUP_WORDS = {"patient", "subject", "user", "customer", "person", "entity", "group", "session", "participant",
               "donor", "household", "account", "client", "speaker", "author", "device", "site", "hospital",
               "family", "animal", "batch", "member", "student", "employee"}
TIME_WORDS = {"date", "time", "timestamp", "datetime", "year", "month", "day", "week", "hour", "dt"}
ID_WORDS = {"id", "uuid", "guid", "index", "record", "row", "serial", "key", "idx"}
CHOOSERS = {"max", "min", "sorted", "argmax", "argmin", "idxmax", "idxmin", "nlargest", "nsmallest", "argsort"}
SPLITTING_MODULES = ("model_selection", "cross_validation", "grid_search")     # the last two: before 0.18
SCALE_FUNCTIONS = {"scale", "minmax_scale", "robust_scale", "maxabs_scale", "quantile_transform", "power_transform"}
APPLIES = {"apply", "transform", "pipe", "map", "applymap", "agg", "aggregate"}
ROLE_WORDS = {"train": TRAIN, "tr": TRAIN, "test": TEST, "te": TEST, "holdout": TEST, "val": VAL, "valid": VAL,
              "validation": VAL, "dev": VAL}


@dataclass(frozen=True)
class Learned:
    """Something a table's values depend on that was computed from many rows."""

    kind: str       # preprocess, select, resample, stat, target_encode, copy; lag: looks back in time (not learned)
    source: str     # the role of the rows it was computed from
    line: int
    name: str
    fold: bool = False   # computed from the training rows of one fold


@dataclass(eq=False)
class Estimator:
    name: str
    category: str   # transformer, selector, resampler, target_encoder, model, pipeline, search, splitter, unknown
    line: int
    steps: list = field(default_factory=list)
    inner: Estimator | None = None
    fitted: Value | None = None
    fit_line: int = 0
    options: dict = field(default_factory=dict)
    transforms: bool = False    # its transform was used, so it acts as a transformer whatever its class

    def learned_kind(self) -> str:
        return {"selector": "select", "resampler": "resample", "target_encoder": "target_encode"}.get(
            self.category, "preprocess")

    def final(self) -> Estimator:
        """The estimator that predicts: the last step of a pipeline, the estimator inside a search."""
        if self.category == "pipeline" and self.steps:
            return self.steps[-1].final()
        if self.category == "search" and self.inner is not None:
            return self.inner.final()
        return self


@dataclass(frozen=True)
class Value:
    kind: str = "other"   # data, stat, estimator, prediction, index, folds, groupby, window, tuple, constant, other
    role: str = UNKNOWN
    learned: frozenset = frozenset()
    origin: int = 0           # which loaded table the rows come from
    subset: bool = False      # some of the rows of its origin
    fold: bool = False        # the role comes from one fold of a cross-validation loop
    column: str | None = None
    target: bool = False
    items: tuple = ()
    estimator: Estimator | None = None
    of: Value | None = None   # prediction: the rows predicted
    constant: object = None
    indexer: bool = False     # .iloc or .loc was taken
    split_out: bool = False   # one output of a split, so its name may say which part it is
    keys: tuple = ()          # groupby keys
    whole: bool = False       # a loaded table with every column still there, apart from `dropped`
    dropped: frozenset = frozenset()
    derived: frozenset = frozenset()    # (column, line) of columns computed from the target
    row_number: int = 0       # the line where reset_index() turned the row number into a column
    cut: int = 0              # the line of the split this part came out of

    def data(self) -> bool:
        return self.kind == "data"


@dataclass
class Event:
    kind: str           # split, fit, eval, cv, held_out_fit, held_out_resample, best_score
    line: int
    value: Value = Value()
    estimator: Estimator | None = None
    loops: tuple = ()
    detail: dict = field(default_factory=dict)


class Returned(Exception):
    def __init__(self, value: Value) -> None:
        self.value = value


def words(name: str) -> set[str]:
    """patient_id -> {patient, id}; userId -> {user, id}."""
    spaced = "".join(" " + c.lower() if c.isupper() else c if c.isalnum() else " " for c in str(name))
    return set(spaced.split())


def looks_like(name: str, vocabulary: set[str]) -> bool:
    return bool(words(name) & vocabulary)


def role_from_name(name: str) -> str | None:
    """X_train, test_df, y_val: the name says which part of a split a variable holds."""
    for word in name.lower().replace("-", "_").split("_"):
        if word in ROLE_WORDS:
            return ROLE_WORDS[word]
    return None


def category_of(qualified: str) -> str:
    name = qualified.rsplit(".", 1)[-1]
    if name in ("Pipeline", "make_pipeline"):
        return "pipeline"
    if name in ("ColumnTransformer", "make_column_transformer", "FeatureUnion", "make_union"):
        return "transformer"
    if any(part in qualified for part in SPLITTING_MODULES):
        if name.endswith("SearchCV"):
            return "search"
        if name.endswith(("Fold", "Split", "Out")):
            return "splitter"
    if any(part in qualified for part in ("over_sampling", "under_sampling", "imblearn.combine")):
        return "resampler"
    if "feature_selection" in qualified:
        return "selector"
    if name in TARGET_ENCODERS:
        return "target_encoder"
    if any(part in qualified for part in TRANSFORMER_MODULES):
        return "transformer"
    if qualified.split(".")[0] in MODEL_LIBRARIES:
        return "model"
    return "unknown"


def constant(node) -> object:
    return node.value if isinstance(node, ast.Constant) else None


def strings(node) -> list[str]:
    """The string constants in a node: "y", ["a", "b"], columns=["a"]."""
    return [n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)]


class Flow:
    """Reads a module once and collects the events the rules need."""

    def __init__(self, tree: ast.Module, strict: bool = False, columns=None, target: str | None = None) -> None:
        self.tree = tree
        self.strict = strict                  # tests set it, so a fault in this reader is not passed over
        self.columns = list(columns or [])    # the columns of the data file, when the audit knows them
        self.group_columns: list[tuple[str, int]] = []    # group-like columns taken out of the features
        self.time_marks: list[tuple[int, str]] = []       # signs that the rows are ordered by time
        self.loop_names: list[set[str]] = []
        self.pieces: set[str] = set()         # names a loop over a table bound to one of its rows or columns
        self.names: dict[str, str] = {}       # local name -> qualified name of what was imported
        self.functions: dict[str, ast.FunctionDef] = {}
        self.env: dict[str, Value] = {}
        self.events: list[Event] = []
        self.loops: list[int] = []
        self.depth = 0
        self.origins = 0
        self.target_columns = self.find_target_columns() | ({target} if target else set())
        self.chooses = self.finds_chooser()

    # ---- set-up

    def find_target_columns(self) -> set[str]:
        """Columns used as the target: the y of fit(X, y) or of train_test_split(X, y), traced to data["..."]."""
        names = set()
        for node in ast.walk(self.tree):
            if not isinstance(node, ast.Call):
                continue
            called = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            takes_y = called in ("fit", "fit_transform", "fit_resample", "train_test_split", "score",
                                 *CROSS_VALIDATION)
            position = 2 if called in CROSS_VALIDATION else 1
            if takes_y and len(node.args) > position and isinstance(node.args[position], ast.Name):
                names.add(node.args[position].id)
            names.update(k.value.id for k in node.keywords if k.arg == "y" and isinstance(k.value, ast.Name))
        columns = set()
        for node in ast.walk(self.tree):
            if not isinstance(node, ast.Assign):
                continue
            for target in node.targets:
                pairs = [(target, node.value)]
                both_tuples = isinstance(target, ast.Tuple) and isinstance(node.value, ast.Tuple)
                if both_tuples and len(target.elts) == len(node.value.elts):
                    pairs = list(zip(target.elts, node.value.elts))
                for name, value in pairs:
                    if isinstance(name, ast.Name) and name.id in names:
                        columns.update(self.column_taken(value))
        return columns

    @staticmethod
    def column_taken(node) -> set[str]:
        """data["y"], data["y"].to_numpy(), data.pop("y"), data.loc[:, "y"]: the one column an expression takes."""
        while True:
            popped = isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "pop"
            if popped and node.args and isinstance(constant(node.args[0]), str):
                return {node.args[0].value}
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                node = node.func.value          # .to_numpy(), .astype(int), .copy()
            elif isinstance(node, ast.Attribute):
                node = node.value               # .values
            else:
                break
        if isinstance(node, ast.Subscript):
            index = node.slice.elts[-1] if isinstance(node.slice, ast.Tuple) and node.slice.elts else node.slice
            if isinstance(constant(index), str):
                return {index.value}
        return set()

    def finds_chooser(self) -> bool:
        """Does the script pick a best score somewhere (max, sorted, argmax, best_params_)?"""
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Call):
                called = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
                if called in CHOOSERS:
                    return True
            if isinstance(node, ast.Attribute) and node.attr in ("best_params_", "best_estimator_", "best_score_"):
                return True
        return False

    def run(self) -> list[Event]:
        self.block(self.tree.body)
        return self.events

    def event(self, kind: str, node, value: Value = Value(), estimator: Estimator | None = None, **detail) -> None:
        self.events.append(Event(kind, node.lineno, value, estimator, tuple(self.loops), detail))

    # ---- statements

    def block(self, statements) -> None:
        for statement in statements:
            try:
                self.statement(statement)
            except Returned:
                raise
            except Exception:       # code this reader does not understand is skipped, not an error
                if self.strict:
                    raise

    def statement(self, node) -> None:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            module = getattr(node, "module", None) or ""
            for alias in node.names:
                full = f"{module}.{alias.name}" if isinstance(node, ast.ImportFrom) else alias.name
                root = alias.name.split(".")[0]
                keeps_path = alias.asname or isinstance(node, ast.ImportFrom)     # `import a.b` binds only `a`
                self.names[alias.asname or root] = full if keeps_path else root
        elif isinstance(node, ast.FunctionDef):
            self.functions[node.name] = node
        elif isinstance(node, ast.Assign):
            value = self.value(node.value)
            for target in node.targets:
                self.assign(target, value, node)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            self.assign(node.target, self.value(node.value), node)
        elif isinstance(node, ast.AugAssign):
            self.assign(node.target, self.combine([self.value(node.target), self.value(node.value)]), node)
        elif isinstance(node, ast.Expr):
            self.value(node.value)
        elif isinstance(node, ast.Delete):
            for target in node.targets:       # del data["column"]
                if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
                    self.take_out(target.value.id, strings(target.slice), node)
        elif isinstance(node, ast.Return):
            raise Returned(self.value(node.value) if node.value is not None else Value())
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            self.loop(node.target, node.iter, node.body, node)
            self.block(node.orelse)
        elif isinstance(node, ast.While):
            self.loops.append(id(node))
            self.block(node.body)
            self.loops.pop()
        elif isinstance(node, ast.If):
            self.value(node.test)
            self.branches(node.body, node.orelse)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                value = self.value(item.context_expr)
                if item.optional_vars is not None:
                    self.assign(item.optional_vars, value, node)
            self.block(node.body)
        elif isinstance(node, ast.Try):
            for part in (node.body, *[h.body for h in node.handlers], node.orelse, node.finalbody):
                self.block(part)

    def branches(self, body, orelse) -> None:
        """Either branch of an if may have run: a table keeps what it learned in one of them."""
        start = dict(self.env)
        self.block(body)
        after_body = self.env
        self.env = dict(start)
        self.block(orelse)
        merged = dict(self.env)
        for name, value in after_body.items():
            other = merged.get(name)
            if other is None or other == value:
                merged[name] = value
            elif value.kind == other.kind and value.kind in ("data", "stat", "prediction", "index"):
                merged[name] = replace(other, learned=other.learned | value.learned,
                                       derived=other.derived | value.derived,
                                       dropped=other.dropped & value.dropped)
            elif other == start.get(name):          # only the first branch set it
                merged[name] = value
        self.env = merged

    def loop(self, target, iterable, body, node) -> None:
        value = self.value(iterable)
        self.loops.append(id(node))
        self.loop_names.append({n.id for n in ast.walk(target) if isinstance(n, ast.Name)})
        self.bind_loop(target, value, node)
        self.block(body)
        self.loops.pop()
        self.loop_names.pop()

    def take_out(self, name: str, columns, node) -> None:
        """Columns removed from a table in place (pop, del)."""
        table = self.env.get(name, Value())
        if table.data():
            self.env[name] = replace(table, dropped=table.dropped | set(columns))
            self.note_groups(columns, node)

    def note_groups(self, columns, node) -> None:
        """A group-like or time-like column taken out of the features says how the rows hang together."""
        self.group_columns += [(c, node.lineno) for c in columns if looks_like(c, GROUP_WORDS)]
        self.time_marks += [(node.lineno, f"column '{c}'") for c in columns if looks_like(c, TIME_WORDS)]

    @staticmethod
    def as_folds(value: Value) -> Value:
        """KFold(n) and StratifiedKFold(y) of old scikit-learn are looped over without .split()."""
        splitter = value.estimator
        if value.kind == "estimator" and splitter is not None and splitter.category == "splitter":
            return Value("folds", estimator=splitter, of=splitter.fitted or Value())
        return value

    def bind_loop(self, target, value: Value, node) -> None:
        value = self.as_folds(value)
        if value.kind == "tuple" and value.items:
            value = replace(value, items=(self.as_folds(value.items[0]), *value.items[1:]))
        if value.kind == "folds":
            self.assign(target, self.fold_parts(value, node), node)
        elif value.kind == "tuple" and value.items:
            first = value.items[0]
            # enumerate(folds) and zip(...) give (counter, item); a list of tuples gives its first tuple
            if first.kind == "folds" and isinstance(target, ast.Tuple) and len(target.elts) == 2:
                self.assign(target.elts[0], Value(), node)
                self.assign(target.elts[1], self.fold_parts(first, node), node)
            else:
                self.assign(target, first, node)
        elif value.data():        # for column in table, for name, column in table.items(), for row in rows
            self.assign(target, replace(value, column=None, whole=False), node)
            self.pieces |= {n.id for n in ast.walk(target) if isinstance(n, ast.Name)}
        else:
            self.assign(target, Value(), node)

    def fold_parts(self, folds: Value, node) -> Value:
        """The (training index, test index) pair of one fold."""
        splitter = folds.estimator
        self.event("split", node, folds.of or Value(), splitter, how="folds", parts=(TRAIN, TEST),
                   **self.split_options(splitter))
        index = replace(folds.of or Value(), kind="index", fold=True, cut=node.lineno)
        return Value("tuple", items=(replace(index, role=TRAIN), replace(index, role=TEST)))

    @staticmethod
    def split_options(splitter: Estimator | None) -> dict:
        if splitter is None:
            return {}
        name = splitter.name
        return {"splitter": name, "groups": "Group" in name, "ordered": name == "TimeSeriesSplit",
                "shuffle": splitter.options.get("shuffle", "Shuffle" in name)}

    def assign(self, target, value: Value, node) -> None:
        if isinstance(target, ast.Name):
            self.pieces.discard(target.id)
            self.env[target.id] = self.named(target.id, value, node)
        elif isinstance(target, (ast.Tuple, ast.List)):
            parts = value.items if value.kind == "tuple" and len(value.items) == len(target.elts) else None
            for i, element in enumerate(target.elts):
                self.assign(element, parts[i] if parts else (Value() if value.kind == "tuple" else value), node)
        elif isinstance(target, ast.Starred):
            self.assign(target.value, value, node)
        elif isinstance(target, ast.Subscript):
            # X[columns] = ..., data["new"] = ..., X.loc[:, columns] = ...: the table takes in what the value learned
            root = target.value
            while isinstance(root, (ast.Attribute, ast.Subscript)):
                root = root.value
            if isinstance(root, ast.Name) and self.env.get(root.id, Value()).data():
                table = self.env[root.id]
                derived = table.derived
                column = constant(target.slice)
                if isinstance(column, str):
                    if value.data() and value.target and column not in self.target_columns:
                        derived = derived | {(column, node.lineno)}
                    table = replace(table, dropped=table.dropped - {column})
                self.env[root.id] = replace(table, learned=table.learned | value.learned, derived=derived)
        elif isinstance(target, ast.Attribute):
            # data.price = ...: a column written through its attribute
            root = target.value
            while isinstance(root, (ast.Attribute, ast.Subscript)):
                root = root.value
            if isinstance(root, ast.Name) and self.env.get(root.id, Value()).data():
                table = self.env[root.id]
                self.env[root.id] = replace(table, learned=table.learned | value.learned,
                                            dropped=table.dropped - {target.attr})

    def named(self, name: str, value: Value, node) -> Value:
        """Give a split output, or a part cut out of the full table, the role its name states."""
        said = role_from_name(name)
        if not value.data() or said is None:
            return replace(value, split_out=False) if value.data() else value
        if value.split_out and said != value.role and not value.fold:
            return replace(value, role=said, split_out=False)
        if value.subset and value.role in (ALL, UNKNOWN):
            self.event("split", node, value, how="subset", parts=(said,))
            return replace(value, role=said, split_out=False, cut=node.lineno)
        return replace(value, split_out=False)

    # ---- expressions

    def value(self, node) -> Value:
        if node is None:
            return Value()
        if isinstance(node, ast.Constant):
            return Value("constant", constant=node.value)
        if isinstance(node, ast.Name):
            return self.env.get(node.id, Value())
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            return Value("tuple", items=tuple(self.value(e) for e in node.elts))
        if isinstance(node, ast.Dict):
            return Value("tuple", items=tuple(self.value(v) for v in node.values if v is not None))
        if isinstance(node, ast.Starred):
            return self.value(node.value)
        if isinstance(node, ast.Attribute):
            return self.attribute(node)
        if isinstance(node, ast.Subscript):
            return self.subscript(node)
        if isinstance(node, ast.Call):
            return self.call(node)
        if isinstance(node, ast.BinOp):
            return self.combine([self.value(node.left), self.value(node.right)])
        if isinstance(node, ast.UnaryOp):
            return self.value(node.operand)
        if isinstance(node, ast.BoolOp):
            return self.combine([self.value(v) for v in node.values])
        if isinstance(node, ast.Compare):
            sides = [self.value(node.left), *[self.value(c) for c in node.comparators]]
            if any(v.kind == "prediction" for v in sides) and any(v.data() for v in sides):
                self.evaluation(node, sides, None)        # predictions held against the true values
            return self.combine(sides)
        if isinstance(node, ast.IfExp):
            return self.combine([self.value(node.body), self.value(node.orelse), self.value(node.test)])
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            return self.comprehension(node)
        if isinstance(node, ast.NamedExpr):
            value = self.value(node.value)
            self.assign(node.target, value, node)
            return value
        return Value()

    def comprehension(self, node) -> Value:
        saved = dict(self.env)
        for generator in node.generators:
            self.loops.append(id(node))
            self.loop_names.append({n.id for n in ast.walk(generator.target) if isinstance(n, ast.Name)})
            self.bind_loop(generator.target, self.value(generator.iter), node)
            for condition in generator.ifs:
                self.value(condition)
        element = node.value if isinstance(node, ast.DictComp) else node.elt
        value = self.value(element)
        del self.loops[len(self.loops) - len(node.generators):]
        del self.loop_names[len(self.loop_names) - len(node.generators):]
        self.env = saved
        if value.data():            # [row[1:] for row in table] is still the table
            return value
        return Value("tuple", items=(value,))

    def combine(self, values: list[Value]) -> Value:
        """The result of an operation between values: the table stays a table and takes in what the others learned."""
        learned = frozenset().union(*[v.learned for v in values])
        for kind in ("prediction", "data", "stat", "index"):
            for value in values:
                if value.kind == kind:
                    return replace(value, learned=learned, target=any(v.target for v in values if v.data()),
                                   column=None, derived=frozenset().union(*[v.derived for v in values]))
        return Value(learned=learned) if learned else Value()

    def attribute(self, node: ast.Attribute) -> Value:
        base = self.value(node.value)
        name = node.attr
        if base.kind == "estimator" and base.estimator is not None:
            estimator = base.estimator
            if name == "best_score_":
                self.event("best_score", node, estimator.fitted or Value(), estimator)
                return Value()
            if name == "best_estimator_":
                return base
            ranks_features = name in ("feature_importances_", "coef_", "scores_", "pvalues_", "support_", "ranking_")
            if ranks_features and estimator.fitted:
                return Value("stat", estimator.fitted.role, frozenset({self.learned_by(estimator, "select")}))
            return Value()
        if base.data():
            if name in ("iloc", "loc", "at", "iat"):
                return replace(base, indexer=True)
            if name == "index":
                return replace(base, kind="index")
            if name == "columns":
                return Value("stat", base.role, frozenset(l for l in base.learned if l.kind == "select"))
            return base
        if base.kind in ("stat", "index", "prediction", "groupby", "window"):
            return base
        return Value()

    def subscript(self, node: ast.Subscript) -> Value:
        base = self.value(node.value)
        index_node = node.slice
        if base.kind == "tuple":
            position = constant(index_node)
            if isinstance(position, int) and -len(base.items) <= position < len(base.items):
                return base.items[position]
            return base.items[0] if base.items else Value()
        rows_node = index_node.elts[0] if isinstance(index_node, ast.Tuple) and index_node.elts else index_node
        index = self.value(index_node) if not isinstance(index_node, ast.Slice) else Value()
        rows = index.items[0] if index.kind == "tuple" and index.items else index
        if base.kind == "groupby":
            return replace(base, column=(strings(index_node) or [None])[0])
        if base.kind in ("stat", "prediction", "index", "window"):
            return replace(base, learned=base.learned | index.learned)
        if not base.data():
            return Value()

        result = replace(base, indexer=False, column=None)
        text = constant(index_node)
        if isinstance(text, str):
            result = replace(result, column=text, target=text in self.target_columns, whole=False)
        elif isinstance(index_node, ast.Tuple) and len(index_node.elts) > 1:
            columns_node = index_node.elts[1]
            everything = (isinstance(columns_node, ast.Slice) and columns_node.lower is None
                          and columns_node.upper is None)
            result = replace(result, whole=result.whole and everything)      # .loc[rows, columns]
        if rows.kind == "index" and rows.role in (TRAIN, TEST, VAL):
            return replace(result, role=rows.role, fold=rows.fold, subset=True, cut=rows.cut or result.cut)
        if isinstance(rows_node, ast.Slice) and isinstance(node.value, ast.Name) and node.value.id in self.pieces:
            return result           # a slice of one row or column is not a cut of the table
        if isinstance(rows_node, ast.Slice) and base.role in (ALL, UNKNOWN):
            # X[:n] and X[n:]: a cut by position; the first part trains, the rest tests
            if (rows_node.lower is None) != (rows_node.upper is None) and rows_node.step is None:
                part = TRAIN if rows_node.lower is None else TEST
                self.event("split", node, base, how="position", parts=(part,), shuffle=False)
                return replace(result, role=part, subset=True, cut=node.lineno)
            return replace(result, subset=True)
        if isinstance(rows_node, (ast.Compare, ast.BoolOp, ast.UnaryOp)) or rows.kind == "data":
            result = replace(result, subset=True)       # a mask picks some of the rows
        elif not isinstance(index_node, (ast.Slice, ast.Tuple)) and not isinstance(text, str):
            result = replace(result, whole=False)       # a list of columns, or names this reader cannot see
        # columns picked with something learned from the rows (a support mask, the best-correlated names)
        picked = frozenset(replace(l, kind="select") if l.kind == "stat" else l for l in index.learned)
        return replace(result, learned=result.learned | picked)

    # ---- calls

    def qualified(self, node) -> str | None:
        """pd.read_csv -> pandas.read_csv, StandardScaler -> sklearn.preprocessing.StandardScaler."""
        parts = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if isinstance(node, ast.Name) and node.id in self.names and node.id not in self.env:
            return ".".join([self.names[node.id], *reversed(parts)])
        return None

    def arguments(self, node: ast.Call) -> tuple[list[Value], dict[str, Value]]:
        return [self.value(a) for a in node.args], {k.arg: self.value(k.value) for k in node.keywords if k.arg}

    def call(self, node: ast.Call) -> Value:
        function = node.func
        qualified = self.qualified(function)
        if qualified is not None:
            return self.library_call(qualified, node)
        if isinstance(function, ast.Name):
            if function.id in self.functions:
                return self.inline(self.functions[function.id], node)
            return self.builtin(function.id, node)
        if isinstance(function, ast.Attribute):
            base = self.value(function.value)
            args, keywords = self.arguments(node)
            if function.attr == "pop" and isinstance(function.value, ast.Name) and base.data():
                self.take_out(function.value.id, strings(node), node)
            if base.kind == "estimator" and base.estimator is not None:
                return self.estimator_method(base.estimator, function.attr, node, args, keywords)
            if base.kind in ("data", "stat", "groupby", "window", "index", "prediction"):
                result = self.data_method(base, function.attr, node, args, keywords)
                if keywords.get("inplace", Value()).constant is True and result.learned:
                    root = function.value
                    while isinstance(root, (ast.Attribute, ast.Subscript)):
                        root = root.value
                    if isinstance(root, ast.Name) and self.env.get(root.id, Value()).data():
                        table = self.env[root.id]
                        self.env[root.id] = replace(table, learned=table.learned | result.learned)
                return result
            if function.attr in ("values", "items", "keys", "copy", "get") and base.kind == "tuple":
                return base
            return self.pass_through(args)
        self.arguments(node)
        return Value()

    def builtin(self, name: str, node: ast.Call) -> Value:
        args, _ = self.arguments(node)
        if name == "next" and args:
            return self.fold_parts(args[0], node) if args[0].kind == "folds" else args[0]
        if name in ("enumerate", "zip", "list", "tuple", "reversed", "sorted", "iter"):
            return args[0] if len(args) == 1 and name != "enumerate" else Value("tuple", items=tuple(args))
        if name and name[0].isupper():       # a class this reader does not know: perhaps a transformer or a model
            return Value("estimator", estimator=Estimator(name, "unknown", node.lineno))
        return Value()

    def inline(self, function: ast.FunctionDef, node: ast.Call) -> Value:
        """Follow a helper defined in the same file with the values it is called with."""
        if self.depth >= 3:
            return Value()
        args, keywords = self.arguments(node)
        return self.inline_with(function, args, keywords)

    def applied(self, function, table: Value, keywords: dict) -> Value | None:
        """table.apply(function): what the function learns goes into the table (None: not a function we see)."""
        by_row = keywords.get("axis", Value()).constant in (1, "columns")
        given = Value() if by_row else replace(table, column=None)     # a single row holds nothing to learn from
        if isinstance(function, ast.Lambda):
            saved = self.env
            self.env = dict(saved)
            for argument in function.args.args[:1]:
                self.env[argument.arg] = given
            try:
                return self.value(function.body)
            finally:
                self.env = saved
        if isinstance(function, ast.Name) and function.id in self.functions and self.depth < 3:
            return self.inline_with(self.functions[function.id], [given], {})
        return None

    def inline_with(self, function: ast.FunctionDef, args: list, keywords: dict) -> Value:
        saved = self.env
        self.env = dict(saved)
        names = [a.arg for a in function.args.args]
        for name, value in zip(names, args):
            self.env[name] = value
        for name, value in keywords.items():
            if name in names:
                self.env[name] = value
        self.depth += 1
        try:
            self.block(function.body)
            result = Value()
        except Returned as returned:
            result = returned.value
        finally:
            self.depth -= 1
            self.env = saved
        return result

    def pass_through(self, args: list[Value], learn_from_all: bool = False) -> Value:
        """An unknown function: what goes in as a table comes out as that table."""
        tables = [a for a in self.flat(args) if a.kind in ("data", "prediction")]
        if not tables:
            carried = frozenset().union(*[a.learned for a in self.flat(args)]) if learn_from_all else frozenset()
            return Value("stat", learned=carried) if carried else Value()
        learned = frozenset().union(*[a.learned for a in self.flat(args)]) if learn_from_all else tables[0].learned
        return replace(tables[0], learned=learned, column=None, indexer=False)

    def flat(self, values) -> list[Value]:
        out = []
        for value in values:
            out.extend(self.flat(value.items) if value.kind == "tuple" else [value])
        return out

    def learned_by(self, estimator: Estimator, kind: str | None = None) -> Learned:
        fitted = estimator.fitted or Value()
        return Learned(kind or estimator.learned_kind(), fitted.role, estimator.fit_line, estimator.name, fitted.fold)

    def new_estimator(self, qualified: str, node: ast.Call) -> Value:
        args, keywords = self.arguments(node)
        name = qualified.rsplit(".", 1)[-1]
        estimator = Estimator(name, category_of(qualified), node.lineno)
        inside = [v.estimator for v in self.flat([*args, *keywords.values()]) if v.kind == "estimator" and v.estimator]
        if estimator.category in ("pipeline", "transformer"):
            estimator.steps = inside
            predicts = inside and inside[-1].final().category in ("model", "unknown", "search")
            if estimator.category == "pipeline" and inside and not predicts:
                estimator.category = "transformer"      # a pipeline of preprocessing steps only
        elif inside:
            estimator.inner = inside[0]
        if estimator.category == "splitter":         # the old kind was given the labels when it was made
            given = [v for v in [*args, *keywords.values()] if v.data()]
            estimator.fitted = given[0] if given else None
        for key in ("shuffle", "cv", "replace"):
            if key in keywords and keywords[key].kind == "constant":
                estimator.options[key] = keywords[key].constant
        return Value("estimator", estimator=estimator)

    def library_call(self, qualified: str, node: ast.Call) -> Value:
        name = qualified.rsplit(".", 1)[-1]
        library = qualified.split(".")[0]
        if name == "train_test_split":
            return self.train_test_split(node)
        if name in CROSS_VALIDATION and any(part in qualified for part in SPLITTING_MODULES):
            args, keywords = self.arguments(node)
            estimator = args[0].estimator if args and args[0].kind == "estimator" else None
            table = args[1] if len(args) > 1 else keywords.get("X", Value())
            splitter = keywords.get("cv", Value()).estimator
            options = self.split_options(splitter)
            options["groups"] = options.get("groups", False) or "groups" in keywords
            self.event("cv", node, table, estimator, **options)
            return Value()
        builds = name in ("make_pipeline", "make_column_transformer", "make_union")
        if builds or (name[0].isupper() and library not in ("pandas", "numpy")):
            return self.new_estimator(qualified, node)
        args, keywords = self.arguments(node)
        if name == "load_data" and "datasets" in qualified:        # (x_train, y_train), (x_test, y_test)
            self.origins += 1
            parts = [Value("tuple", items=(Value("data", role, origin=self.origins, subset=True, cut=node.lineno),) * 2)
                     for role in (TRAIN, TEST)]
            return Value("tuple", items=tuple(parts))
        if name in READERS or "datasets" in qualified and name.startswith(("load_", "fetch_", "make_")):
            self.origins += 1
            path = str(args[0].constant).lower() if args and isinstance(args[0].constant, str) else ""
            role = next((r for word, r in (("train", TRAIN), ("test", TEST), ("valid", VAL)) if word in path), ALL)
            if "parse_dates" in keywords:
                self.time_marks.append((node.lineno, "parse_dates"))
            return Value("data", role, origin=self.origins, whole=name in READERS)
        if name in JOINERS:
            return self.join(args, keywords, node)
        if qualified.startswith("sklearn.metrics") and name not in ("make_scorer", "get_scorer"):
            self.evaluation(node, args, None)
            return Value()
        if qualified == "sklearn.utils.resample":
            table = self.pass_through(args)
            if keywords.get("replace", Value("constant", constant=True)).constant is not False and table.data():
                return replace(table, learned=table.learned | {Learned("copy", table.role, node.lineno, "resample")})
            return table
        if name in ("qcut", "cut") and library == "pandas" and args and args[0].data():
            bins = args[1] if len(args) > 1 else keywords.get("q", keywords.get("bins", Value()))
            if name == "qcut" or isinstance(bins.constant, int):     # the bin edges come from the rows
                edges = Learned("stat", args[0].role, node.lineno, name, args[0].fold)
                return replace(args[0], learned=args[0].learned | {edges})
            return args[0]
        if name in SCALE_FUNCTIONS and "sklearn.preprocessing" in qualified and args and args[0].data():
            if keywords.get("axis", Value()).constant == 1:
                return args[0]
            fitted = Learned("preprocess", args[0].role, node.lineno, name, args[0].fold)
            return replace(args[0], learned=args[0].learned | {fitted}, column=None)
        if name == "to_datetime" and library == "pandas":
            self.time_marks.append((node.lineno, "to_datetime"))
        if library == "numpy" and name in STATISTICS and args and args[0].kind in ("data", "stat"):
            return self.statistic(args[0], name, node, keywords, args[1:])
        return self.pass_through(args, learn_from_all=library in ("numpy", "pandas", "scipy"))

    def train_test_split(self, node: ast.Call) -> Value:
        args, keywords = self.arguments(node)
        tables = [a for a in args if a.kind in ("data", "other", "prediction")]
        shuffle = keywords.get("shuffle", Value("constant", constant=True)).constant is not False
        first = next((t for t in tables if t.data()), Value())
        parts = (TRAIN, VAL) if first.role == TRAIN else (VAL, TEST) if first.role == TEST else (TRAIN, TEST)
        for table in tables:
            if table.data():
                self.event("split", node, table, how="train_test_split", parts=parts, shuffle=shuffle,
                           groups=False, stratify="stratify" in keywords)
        items = []
        for table in tables:
            table = table if table.data() else Value("data", first.role, origin=first.origin)
            items += [replace(table, role=part, split_out=True, subset=True, column=None, cut=node.lineno)
                      for part in parts]
        return Value("tuple", items=tuple(items))

    def join(self, args: list[Value], keywords: dict, node) -> Value:
        """pd.concat and friends. Training and test rows put back together are all rows again."""
        tables = [v for v in self.flat(args) if v.data()]
        if not tables:
            return self.pass_through(args)
        learned = frozenset().union(*[t.learned for t in tables])
        roles = {t.role for t in tables}
        called = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
        sideways = (keywords.get("axis", Value()).constant in (1, "columns")
                    or called in ("hstack", "column_stack", "merge"))
        role = tables[0].role if len(roles) == 1 else ALL
        result = replace(tables[0], role=role, learned=learned, column=None, fold=all(t.fold for t in tables),
                         subset=all(t.subset for t in tables) and len(roles) == 1)
        derived = frozenset().union(*[t.derived for t in tables])
        if sideways:        # columns come back with the table they are in, the target too
            back = {t.column for t in tables[1:] if t.column}
            if any(t.target for t in tables[1:]):
                back |= self.target_columns
            result = replace(result, dropped=result.dropped - back, derived=derived)
        else:
            result = replace(result, dropped=frozenset.intersection(*[t.dropped for t in tables]),
                             whole=all(t.whole for t in tables), derived=derived)
        if not sideways and len(tables) > 1 and len(roles) == 1:
            # the same rows twice: the full table with a part of itself, or with a changed copy of itself
            whole = [t for t in tables if not t.subset]
            same_origin = len({t.origin for t in tables}) == 1 and tables[0].origin != 0
            again = len(whole) > 1 or len(tables) > len(whole)
            if same_origin and whole and again and not any(item.kind == "copy" for item in learned):
                result = replace(result, learned=learned | {Learned("copy", role, node.lineno, "rows added again")})
        return result

    def evaluation(self, node, args: list[Value], estimator: Estimator | None, rows: Value | None = None) -> None:
        """A score is computed: by which model, on which rows."""
        values = self.flat(args)
        prediction = next((v for v in values if v.kind == "prediction"), None)
        if prediction is not None:
            estimator, rows = prediction.estimator, prediction.of
        if rows is None:
            rows = next((v for v in values if v.data()), None)
        if rows is None:
            return
        fitted = estimator.fitted if estimator is not None else None
        looping = set().union(*self.loop_names) if self.loop_names else set()
        varies = any(isinstance(n, ast.Name) and n.id in looping for n in ast.walk(node))
        self.event("eval", node, rows, estimator, fitted=fitted, fit_line=estimator.fit_line if estimator else 0,
                   truth=next((v for v in values if v.data()), None), varies=varies)

    def estimator_method(self, estimator: Estimator, method: str, node, args, keywords) -> Value:
        table = args[0] if args else keywords.get("X", Value())
        this = Value("estimator", estimator=estimator)
        if estimator.category == "splitter":
            if method == "split":
                return Value("folds", estimator=estimator, of=table if table.data() else Value())
            return this
        if method in ("fit", "fit_transform", "fit_resample", "fit_predict"):
            estimator.fitted, estimator.fit_line = table, node.lineno
            if method == "fit_resample":
                if table.role in HELD_OUT and not table.fold:
                    self.event("held_out_resample", node, table, estimator)
                learned = table.learned | {Learned("resample", table.role, node.lineno, estimator.name, table.fold)}
                target = args[1] if len(args) > 1 else Value("data", table.role)
                return Value("tuple", items=(replace(table, learned=learned, column=None),
                                             replace(target, role=table.role, learned=target.learned | learned)))
            if table.role in HELD_OUT and not table.fold:
                self.event("held_out_fit", node, table, estimator, method=method)
            if method == "fit_transform":
                estimator.transforms = True
                return replace(table, learned=table.learned | {self.learned_by(estimator)}, column=None)
            self.event("fit", node, table, estimator, eval_set=self.flat([keywords.get("eval_set", Value())]),
                       validation_data=self.flat([keywords.get("validation_data", Value())]),
                       callbacks="callbacks" in keywords)
            if estimator.category == "search":
                self.event("cv", node, table, estimator, groups="groups" in keywords, search=True)
            if method == "fit_predict":
                return Value("prediction", table.role, estimator=estimator, of=table)
            return this
        if method == "transform":
            estimator.transforms = True
            return replace(table, learned=table.learned | {self.learned_by(estimator)}, column=None)
        if method in PREDICTS:
            return Value("prediction", table.role, estimator=estimator, of=table, fold=table.fold)
        if method in ("score", "evaluate"):
            self.evaluation(node, [], estimator, rows=table)
            return Value()
        if method == "get_support":
            return Value("stat", (estimator.fitted or Value()).role, frozenset({self.learned_by(estimator, "select")}))
        if method in ("set_params", "set_output"):
            return this
        return Value()

    def statistic(self, base: Value, name: str, node, keywords, args=()) -> Value:
        axis = keywords.get("axis", Value()).constant
        if axis in (1, "columns"):
            return base                                   # inside each row: nothing is learned from other rows
        encodes_target = base.kind == "groupby" and (base.column in self.target_columns or base.target)
        with_target = any(a.target for a in args)
        kind = "target_encode" if encodes_target else "stat"
        label = f"{name} with the target" if with_target else name
        learned = base.learned | {Learned(kind, base.role, node.lineno, label, base.fold)}
        return Value("stat", base.role, learned, fold=base.fold)

    def data_method(self, base: Value, method: str, node, args, keywords) -> Value:
        values = [*args, *keywords.values()]
        if base.kind == "window":
            return replace(base, kind="data") if method not in WINDOWS else base
        if base.kind == "groupby":
            if method in STATISTICS or method in ("transform", "agg", "aggregate", "apply", "size", "rank", "cumcount"):
                named = strings(node)[0] if method == "transform" and strings(node) else method
                return self.statistic(base, named, node, {})
            return base
        if base.kind in ("stat", "index", "prediction"):
            return replace(base, learned=base.learned | frozenset().union(*[v.learned for v in values]))
        if method in STATISTICS:
            return self.statistic(base, method, node, keywords, args)
        if method in APPLIES and node.args:
            result = self.applied(node.args[0], base, keywords)
            if result is not None:
                return replace(base, learned=base.learned | result.learned, column=None)
        if method == "rank":
            return replace(base, learned=base.learned | {Learned("stat", base.role, node.lineno, "rank", base.fold)})
        if method == "groupby":
            keys = tuple(strings(node.args[0])) if node.args else ()
            return replace(base, kind="groupby", keys=keys, column=None, target=False)
        if method in WINDOWS:
            back = Learned("lag", base.role, node.lineno, method, base.fold)
            kind = "window" if method in ("rolling", "expanding", "ewm") else "data"
            return replace(base, kind=kind, learned=base.learned | {back})
        if method == "sort_values":
            if any(looks_like(c, TIME_WORDS) for c in strings(node)):
                self.time_marks.append((node.lineno, "sorted by " + strings(node)[0]))
            return base
        if method == "reset_index":
            keeps = keywords.get("drop", Value()).constant is not True and base.whole
            return replace(base, row_number=node.lineno) if keeps else base
        if method in ("select_dtypes", "filter", "get", "xs", "pivot", "pivot_table", "melt", "stack", "unstack"):
            return replace(base, whole=False)
        if method == "sample":
            if keywords.get("replace", Value()).constant is True:
                copies = Learned("copy", base.role, node.lineno, "sample(replace=True)", base.fold)
                return replace(base, subset=True, learned=base.learned | {copies})
            whole = keywords.get("frac", Value()).constant == 1
            return base if whole else replace(base, subset=True)
        if method == "drop":
            rows = next((v for v in values if v.kind == "index" and v.role in (TRAIN, TEST, VAL)), None)
            if rows is not None and base.role in (ALL, UNKNOWN):      # data.drop(train.index): the other part
                other = TEST if rows.role == TRAIN else TRAIN
                self.event("split", node, base, how="rest", parts=(other,))
                return replace(base, role=other, subset=True, cut=node.lineno)
            named = set(strings(node)) | {v.constant for v in self.flat(values) if isinstance(v.constant, str)}
            self.note_groups(sorted(named), node)
            return replace(base, column=None, dropped=base.dropped | named)
        if method == "pop" and node.args and isinstance(constant(node.args[0]), str):
            name = node.args[0].value
            return replace(base, column=name, target=name in self.target_columns)
        if method in ("query", "head", "tail", "nlargest", "nsmallest", "dropna", "drop_duplicates"):
            return replace(base, subset=True) if method in ("query", "head", "tail", "nlargest", "nsmallest") else base
        if method in TAKES_VALUES:
            learned = base.learned | frozenset().union(*[v.learned for v in self.flat(values)])
            return replace(base, learned=learned, column=None)
        return replace(base, indexer=False)
