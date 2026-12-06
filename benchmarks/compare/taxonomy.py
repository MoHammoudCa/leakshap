"""The leakage taxonomy table for the paper: Kapoor & Narayanan's 8 types, plus test-set reuse, against each tool.

Each cell has two parts:
- what the tool's own documentation says it does for that type (written before any run, as in `matrix.py`);
- for the tools that were run, how many planted cases of that type the tool reported (`compare.categories`
  decides what counts as finding a leak). Where a type mixes leaks that tools see very differently (oversampling
  vs. other preprocessing; a known vs. a hidden group), the parts are counted separately, so a pooled number
  cannot hide a blind spot.

leakr and BORG are described from their documentation only. They are run in WP4c, and their cells then get
observed numbers in the same way.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .matrix import NAMES as RUN_NAMES
from .matrix import SOURCES as RUN_SOURCES
from .matrix import TOOLS as RUN_TOOLS

DOCUMENTATION_ONLY = ["leakr", "borg"]
TOOLS = RUN_TOOLS + DOCUMENTATION_ONLY
NAMES = {**RUN_NAMES, "leakr": "leakr", "borg": "BORG"}
SOURCES = {
    **RUN_SOURCES,
    "leakr": "leakr 0.1.0 reference manual and README on CRAN (published 26 October 2025), "
             "github.com/cherylisabella/leakr",
    "borg": "BORG reference manual and README on CRAN (version 0.3.1, 29 March 2026), github.com/gcol33/BORG",
}
NOT_RUN = "not run yet (WP4c)"


@dataclass(frozen=True)
class LeakType:
    code: str
    name: str
    planted: tuple[tuple[str, tuple[str, ...]], ...]   # (part label, planted scenarios); empty: none planted
    documented: dict[str, str] = field(default_factory=dict)
    outside_taxonomy: bool = False


TYPES = [
    LeakType("L1.1", "No test set", (), {
        "leakdeflator": "refuses a split without test rows; a test set copied from training shows as exact copies",
        "deepchecks": "partly (exact copies of training rows in the test set)",
        "yang": "no", "leakagedetector": "no",
        "bioleak": "prevents (builds the resampling plan itself)",
        "leakr": "partly (train/test contamination)",
        "borg": "partly (index overlap and duplicate rows)"}),
    LeakType("L1.2", "Preprocessing on training and test data", (("oversampling", ("smote", "oversampling_code")), ("other preprocessing", ("preprocessing_code",))), {
        "leakdeflator": "oversampling: finds and fixes it in the data; other preprocessing: sensitivity analysis only",
        "deepchecks": "no",
        "yang": "finds it in the code", "leakagedetector": "finds it in the code",
        "bioleak": "prevents (fits preprocessing inside folds); does not check user code",
        "leakr": "not documented",
        "borg": "finds it in fitted preprocessing objects (scaler, PCA, recipe)"}),
    LeakType("L1.3", "Feature selection on training and test data", (("", ("selection_code",)),), {
        "leakdeflator": "no (a code-level leak; script checks are planned)",
        "deepchecks": "no",
        "yang": "finds it in the code (reported as preprocessing)",
        "leakagedetector": "finds it in the code (reported as preprocessing)",
        "bioleak": "prevents (fits the pipeline inside folds)",
        "leakr": "not documented", "borg": "not documented"}),
    LeakType("L1.4", "Duplicates in training and test data", (("", ("dup", "near", "duplicates_code")),), {
        "leakdeflator": "finds exact and near copies and removes them",
        "deepchecks": "partly (exact copies)",
        "yang": "no (copies in the data are not visible in code)",
        "leakagedetector": "no (copies in the data are not visible in code)",
        "bioleak": "finds near duplicates",
        "leakr": "finds exact and near duplicates",
        "borg": "finds duplicate rows and index overlap"}),
    LeakType("L2", "Illegitimate features", (("", ("proxy",)),), {
        "leakdeflator": "partly: flags target proxies for the user to confirm",
        "deepchecks": "finds features strongly tied to the label",
        "yang": "no", "leakagedetector": "no",
        "bioleak": "finds them (target-leakage scan)",
        "leakr": "finds them (target leakage)",
        "borg": "finds them (correlation with the target above 0.95)"}),
    LeakType("L3.1", "Temporal leakage", (("", ("temporal", "split_time_code")),), {
        "leakdeflator": "finds and fixes it, given a time column",
        "deepchecks": "finds it, given a date column",
        "yang": "no", "leakagedetector": "no",
        "bioleak": "prevents (time-ordered splits); no check of a given split",
        "leakr": "finds it (temporal misalignment)",
        "borg": "finds it (test data older than training data)"}),
    LeakType("L3.2", "Non-independence between training and test", (("group column known", ("group", "split_groups_code")), ("hidden group", ("hidden",))), {
        "leakdeflator": "finds and fixes it, given a group column; searches for a hidden group key otherwise",
        "deepchecks": "no",
        "yang": "no", "leakagedetector": "no",
        "bioleak": "prevents (grouped splits); its audit sees the shared entities as near duplicates",
        "leakr": "partly (shared IDs between training and test)",
        "borg": "finds it, given a group column"}),
    LeakType("L3.3", "Sampling bias in the test distribution", (), {
        "leakdeflator": "no (needs domain knowledge; stated as a limit)",
        "deepchecks": "no", "yang": "no", "leakagedetector": "no", "bioleak": "no",
        "leakr": "no", "borg": "no"}),
    LeakType("reuse", "Test-set reuse (outside the 8 types)", (("", ("multi_test_code",)),), {
        "leakdeflator": "no",
        "deepchecks": "no",
        "yang": "finds it in the code", "leakagedetector": "finds it in the code",
        "bioleak": "prevents (nested resampling)",
        "leakr": "not documented", "borg": "not documented"}, outside_taxonomy=True),
]


def _observed(table: pd.DataFrame, tool: str, planted: tuple[str, ...]) -> tuple[int, int] | None:
    rows = table[(table["tool"] == tool) & (table["status"] == "ok")]
    values = [rows[f"found_{leak}"].dropna() for leak in planted if f"found_{leak}" in rows.columns]
    values = pd.concat(values) if values else pd.Series(dtype=float)
    if values.empty:
        return None
    return int(values.astype(bool).sum()), int(len(values))


def _observed_parts(table: pd.DataFrame, tool: str, kind: LeakType) -> list[tuple[str, int, int]] | None:
    parts = []
    for label, planted in kind.planted:
        counted = _observed(table, tool, planted)
        if counted is not None:
            parts.append((label, *counted))
    return parts or None


def build(table: pd.DataFrame) -> list[dict]:
    """One row per leak type: its documented cells and, per tool, a list of (part, found, cases), or None."""
    rows = []
    for kind in TYPES:
        observed = {tool: (None if tool in DOCUMENTATION_ONLY or not kind.planted
                           else _observed_parts(table, tool, kind)) for tool in TOOLS}
        rows.append({"code": kind.code, "name": kind.name, "documented": dict(kind.documented),
                     "observed": observed, "outside_taxonomy": kind.outside_taxonomy})
    return rows


def _cell(row: dict, tool: str) -> str:
    text = row["documented"][tool]
    if tool in DOCUMENTATION_ONLY:
        return f"{text}; {NOT_RUN}"
    if row["observed"][tool] is not None:
        parts = [f"{label + ' ' if label else ''}{hits} of {total}" for label, hits, total in row["observed"][tool]]
        text += "; observed " + ", ".join(parts)
    return text


def _label(row: dict) -> str:
    return row["name"] if row["outside_taxonomy"] else f"{row['code']} {row['name']}"


def notes() -> str:
    return ("Types L1.1 to L3.3 follow Kapoor & Narayanan (Patterns, 2023); test-set reuse is not one of them. "
            "Each cell gives the tool's documented capability, then, for the tools that were run, how many planted "
            "cases of that type it reported (counted separately where a type has parts that tools see differently; "
            f"no cases were planted for L1.1 and L3.3). L2 uses the lenient rule: any flagged feature counts in a case "
            "with a planted proxy, because the WP4b records do not name the flagged column; strict counts come "
            f"from WP4c. leakr and BORG are described from their documentation and are run in WP4c. Sources: "
            + "; ".join(f"{NAMES[t]}: {SOURCES[t]}" for t in TOOLS) + ".")


def to_markdown(rows: list[dict]) -> str:
    lines = ["| Leak type | " + " | ".join(NAMES[t] for t in TOOLS) + " |", "|---" * (len(TOOLS) + 1) + "|"]
    lines += [f"| {_label(row)} | " + " | ".join(_cell(row, t) for t in TOOLS) + " |" for row in rows]
    return "\n".join(lines) + "\n\n" + notes() + "\n"


def _latex(text: str) -> str:
    for char, escaped in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
        text = text.replace(char, escaped)
    return text


def to_latex(rows: list[dict]) -> str:
    columns = "p{2.6cm}" + "p{1.9cm}" * len(TOOLS)
    lines = [rf"\begin{{tabular}}{{{columns}}}", r"\hline",
             "Leak type & " + " & ".join(_latex(NAMES[t]) for t in TOOLS) + r" \\", r"\hline"]
    lines += [_latex(_label(row)) + " & " + " & ".join(_latex(_cell(row, t)) for t in TOOLS) + r" \\"
              for row in rows]
    lines += [r"\hline", r"\end{tabular}"]
    return "\n".join(lines) + "\n"
