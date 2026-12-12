"""The comparison summary: capability matrix, detection on planted data, detection on generated scripts,
false alarms, and bioLeak's inflation estimates."""
from __future__ import annotations

import json

import pandas as pd

from .matrix import NAMES, ROWS, SOURCES, TOOLS


def _rate(values) -> str:
    values = pd.Series(values).dropna()
    return f"{values.astype(float).mean():.0%} ({len(values)})" if len(values) else "-"


def _ran(table: pd.DataFrame) -> pd.DataFrame:
    return table[table["status"] == "ok"]


def summarise(table: pd.DataFrame, env: dict) -> str:
    lines = ["# Tool comparison", ""]
    tools = env.get("tools", {})
    lines += ["| Tool | Version | Cases run |", "| --- | --- | --- |"]
    for tool in TOOLS:
        version = "this commit" if tool == "leakdeflator" else tools.get(tool, "-")
        rows = table[table["tool"] == tool]
        lines.append(f"| {NAMES[tool]} | {version} | {len(_ran(rows))} of {len(rows)} |")
    lines += ["", f"bioLeak permutation test: {env.get('bioleak_permutations', '-')}. "
              "Every tool runs with its default settings otherwise.", ""]

    detection = _ran(table[table["tool"].isin(TOOLS)])
    data = detection[detection["kind"] == "data"]
    code = detection[detection["kind"] == "code"]
    lines += ["## Capability matrix", "",
              "Documented capability, then the observed share of planted cases where the tool reported that kind "
              "of leak (cases run).", "",
              "| Leak | " + " | ".join(NAMES[t] for t in TOOLS) + " |", "|---" * (len(TOOLS) + 1) + "|"]
    planted_of = {"overlap": ["dup", "near"], "oversampling": ["smote", "oversampling_code"],
                  "group": ["group"], "time": ["temporal", "split_time_code"], "proxy": ["proxy"],
                  "preprocessing": ["preprocessing_code", "selection_code"], "multi_test": ["multi_test_code"]}
    for label, category, documented in ROWS:
        cells = []
        for tool in TOOLS:
            cell = documented[tool]
            if category and label != "Entity on both sides (no group column)":
                leaks = planted_of[category]
                cols = [f"found_{leak}" for leak in leaks if f"found_{leak}" in detection.columns]
                rows = detection[detection["tool"] == tool]
                values = pd.concat([rows[c] for c in cols]).dropna() if cols else pd.Series(dtype=float)
                if len(values):
                    cell += f"; observed {_rate(values)}"
            elif label == "Entity on both sides (no group column)" and "found_hidden" in detection.columns:
                values = detection.loc[detection["tool"] == tool, "found_hidden"].dropna()
                if len(values):
                    cell += f"; observed {_rate(values)}"
            cells.append(cell)
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "Sources: " + "; ".join(f"{NAMES[t]}: {SOURCES[t]}" for t in TOOLS) + ".", ""]

    lines += ["## Planted data (LeakBench scenarios)", "",
              "Share of cases where the tool reported the planted leak's kind (and any alarm at all).", "",
              "| Planted | " + " | ".join(NAMES[t] for t in TOOLS if t in set(data["tool"])) + " |",
              "|---" * (1 + len(set(data["tool"]) & set(TOOLS))) + "|"]
    present = [t for t in TOOLS if t in set(data["tool"])]
    for leak in ["dup", "near", "group", "hidden", "temporal", "proxy", "proxy_strict", "smote"]:
        col = f"found_{leak}"
        if col not in data.columns or data[col].dropna().empty:
            continue
        cells = []
        for tool in present:
            rows = data[(data["tool"] == tool) & data[col].notna()]
            cells.append(f"{_rate(rows[col])}, any alarm {_rate(rows['any_alarm'])}")
        lines.append(f"| {leak} | " + " | ".join(cells) + " |")
    clean = data[data["scenario"] == "clean"]
    if len(clean):
        lines.append("| **nothing planted: false alarms** | " + " | ".join(
            _rate(clean.loc[clean["tool"] == t, "any_alarm"]) for t in present) + " |")
        lines += ["", "False alarms on the clean data, by what was reported:", ""]
        for tool in present:
            rows = clean[clean["tool"] == tool]
            counts = rows.loc[rows["reported"].fillna("") != "", "reported"].value_counts()
            lines.append(f"- {NAMES[tool]}: " + (", ".join(f"{k} ({v})" for k, v in counts.items()) or "none"))

    if len(code):
        present = [t for t in TOOLS if t in set(code["tool"])]
        lines += ["", "## Generated scripts (code-level leaks)", "",
                  "Leaky scripts: share where the tool reported the leak's kind. Clean twins: any alarm.", "",
                  "| Scenario | " + " | ".join(NAMES[t] for t in present) + " |", "|---" * (1 + len(present)) + "|"]
        for scenario, group in code.groupby("scenario", sort=False):
            col = f"found_{scenario}"
            cells = []
            for tool in present:
                leaky = group[(group["tool"] == tool) & (group["variant"] == "leaky")]
                twin = group[(group["tool"] == tool) & (group["variant"] == "clean")]
                cells.append(f"{_rate(leaky[col]) if col in leaky else '-'}; clean twin alarm {_rate(twin['any_alarm'])}")
            lines.append(f"| {scenario} | " + " | ".join(cells) + " |")

    delta = table[table["tool"] == "bioleak_delta"]
    if len(delta):
        lines += ["", "## bioLeak's inflation estimate (Delta LSI) on split leaks", "",
                  "bioLeak compares a naive pipeline with a guarded one that the user builds from a known group or "
                  "time column. Where no column is known (hidden groups), it cannot build the guarded pipeline.", "",
                  "| Planted | Cases | Estimate given | Valid interval | Median Delta LSI (bioLeak's metric) |",
                  "| --- | --- | --- | --- | --- |"]
        for planted, group in delta.groupby("planted"):
            details = [json.loads(d) for d in group["detail"]]
            given = [d for d in details if d.get("delta_lsi") is not None]
            valid = [d for d in given if d.get("inference_valid")]
            median = pd.Series([d["delta_lsi"] for d in given]).median() if given else float("nan")
            lines.append(f"| {planted} | {len(group)} | {len(given)} | {len(valid)} | {median:.3f} |")
    lines += ["", f"Run time {env.get('minutes', '-')} minutes with {env.get('jobs', 1)} jobs."]
    return "\n".join(lines)
