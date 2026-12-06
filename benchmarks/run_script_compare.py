"""Run LeakDeflator's script check and the other script tools on the same scripts.

    python benchmarks/run_script_compare.py --out benchmarks/results/script_checks --yang ~/leakbench-tools/yang

Three sets of scripts:

- "ours": the 84 scripts of `compare/script_cases.py`. The rules were written against them, so this set
  shows coverage, not accuracy.
- "paper": the 28 scripts of the paper's tool comparison (`compare/codegen.py`).
- "yang": the test files of Yang et al.'s tool (real notebooks, with the leaks its authors expect), read from
  a clone of their repository. Nothing of ours was written on them.

Tools that are not installed are left out (see `compare/setup/script_tools.sh`).
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from compare import codegen, script_cases, script_tools  # noqa: E402
from compare.script_tools import OVERLAP, PREPROCESSING, Flag, names  # noqa: E402

PAPER_RULES = {"oversampling_code": "S4", "preprocessing_code": "S1", "selection_code": "S2",
               "multi_test_code": "S11", "split_groups_code": "S12", "split_time_code": "S13"}


def our_scripts(folder: Path) -> list[dict]:
    out = []
    for case in script_cases.CASES:
        path = folder / "ours" / f"{case.rule}_{case.variant}_{case.name}.py"
        out.append({"set": "ours", "name": path.stem, "path": path, "text": case.text, "rule": case.rule,
                    "leaky": case.leaky, "level": case.level})
    for script in codegen.all_scripts():
        if script.scenario == "duplicates_code":       # the leak is in the data, not in the code
            continue
        path = folder / "paper" / f"{script.name}.py"
        out.append({"set": "paper", "name": path.stem, "path": path, "text": script.text,
                    "rule": PAPER_RULES[script.scenario], "leaky": script.variant == "leaky",
                    "level": "possible" if script.scenario.startswith("split_") else "found"})
    return out


def yang_labels(repository: Path) -> dict[str, dict]:
    """The leaks Yang et al.'s own tests expect: file -> {"preprocessing": bool, "overlap": bool}."""
    labels: dict[str, dict] = {}
    for kind in ("preprocessing", "overlap"):
        tree = ast.parse((repository / "tests" / f"test_{kind}.py").read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            is_case = isinstance(node, ast.Call) and getattr(node.func, "id", "") == "template" and len(node.args) == 2
            if is_case and isinstance(node.args[0], ast.Constant) and isinstance(node.args[1], ast.List):
                labels.setdefault(node.args[0].value, {})[kind] = bool(node.args[1].elts)
    return labels


def yang_scripts(repository: Path) -> list[dict]:
    out = []
    for name, expected in sorted(yang_labels(repository).items()):
        path = repository / "tests" / "inputs" / name
        if path.is_file():
            out.append({"set": "yang", "name": path.stem, "path": path, "text": None, **expected})
    return out


def run_all(scripts: list[dict], tools: list[str], cache: Path, jobs: int) -> pd.DataFrame:
    for script in scripts:
        if script["text"] is not None:
            script["path"].parent.mkdir(parents=True, exist_ok=True)
            script["path"].write_text(script["text"], encoding="utf-8")

    def one(task):
        tool, script = task
        saved = cache / tool / script["set"] / f"{script['name']}.json"
        if saved.exists():
            raw = json.loads(saved.read_text())
        else:
            found = script_tools.flags(tool, script["path"])
            raw = None if found is None else [[sorted(f.rules), f.level, f.code, f.line] for f in found]
            saved.parent.mkdir(parents=True, exist_ok=True)
            saved.write_text(json.dumps(raw))
        found = None if raw is None else [Flag(frozenset(r), level, code, line) for r, level, code, line in raw]
        row = {k: v for k, v in script.items() if k not in ("path", "text")}
        row.update(tool=tool, failed=found is None)
        found = found or []
        row["found"] = " ".join(sorted({f.code for f in found if f.level == "found"}))
        row["possible"] = " ".join(sorted({f.code for f in found if f.level == "possible"}))
        if script["set"] == "yang":
            for kind, rules in (("preprocessing", PREPROCESSING), ("overlap", OVERLAP)):
                row[f"says_{kind}"] = names(found, rules)
                row[f"says_{kind}_any"] = names(found, rules, "any")
        else:
            rule = {script["rule"]}
            every = {f"S{i}" for i in range(1, 17)}
            row["named"] = names(found, rule)
            row["named_any"] = names(found, rule, "any")
            row["flagged"] = names(found, every)
            row["flagged_any"] = names(found, every, "any")
        return row

    tasks = [(tool, script) for tool in tools for script in scripts]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return pd.DataFrame(list(pool.map(one, tasks)))


def share(mask) -> str:
    return f"{int(mask.sum())} of {len(mask)}"


def summarise(runs: pd.DataFrame, tools: list[str]) -> str:
    lines = ["# Script checks next to the other script tools", "",
             "Found: the tool's own strongest level. Any: found or possible (see `compare/script_tools.py`).",
             "A finding counts for every rule it could reasonably mean. Findings that are not about leakage are "
             "left out.", ""]
    versions = ", ".join(f"{tool} {script_tools.VERSIONS[tool]}" for tool in tools if tool in script_tools.VERSIONS)
    lines += [f"Tools: {versions}.", ""]

    for name, title, note in (
            ("ours", "The 84 development scripts", "LeakDeflator's rules were written against these scripts, so its "
             "own row shows coverage, not accuracy."),
            ("paper", "The scripts of the paper's comparison", "Written for Yang et al. and LeakageDetector, before "
             "the script check existed. The group and time splits cannot be settled from code, so they count under "
             "\"any\".")):
        part = runs[runs["set"] == name]
        if part.empty:
            continue
        lines += [f"## {title}", "", note, "",
                  "| Tool | Leaky, named (found) | Leaky, named (any) | Clean, flagged (found) | Clean, flagged (any) | Failed |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for tool in tools:
            rows = part[part["tool"] == tool]
            is_leaky = rows["leaky"].astype(bool)
            leaky, clean = rows[is_leaky], rows[~is_leaky]
            certain = leaky[leaky["level"] == "found"]
            lines.append(f"| {tool} | {share(certain['named'].astype(bool))} | {share(leaky['named_any'].astype(bool))} "
                         f"| {share(clean['flagged'].astype(bool))} | {share(clean['flagged_any'].astype(bool))} "
                         f"| {int(rows['failed'].sum())} |")
        lines.append("")
        if name == "ours":
            leaky = part[part["leaky"].astype(bool)]
            table = leaky.groupby(["rule", "tool"])["named_any"].agg(lambda s: f"{int(s.sum())}/{len(s)}").unstack()
            order = sorted(table.index, key=lambda r: int(r[1:]))
            lines += ["Leaky scripts named, by rule (found or possible):", "",
                      "| Rule | " + " | ".join(tools) + " |", "| --- |" + " --- |" * len(tools)]
            lines += [f"| {rule} | " + " | ".join(table.loc[rule, tool] for tool in tools) + " |" for rule in order]
            lines.append("")

    part = runs[runs["set"] == "yang"]
    if not part.empty:
        lines += ["## Yang et al.'s test files", "",
                  "Real notebooks from their repository, with the leaks their own tests expect. Nothing of "
                  "LeakDeflator was written on them. Hit: a leak they expect is named. False alarm: a leak is named "
                  "where they expect none. Found level only.", "",
                  "| Tool | Preprocessing: hits | Preprocessing: false alarms | Overlap: hits | Overlap: false alarms | Failed |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for tool in tools:
            rows = part[part["tool"] == tool]
            cells = []
            for kind in ("preprocessing", "overlap"):
                known = rows[rows[kind].notna()]
                expected = known[kind].astype(bool)
                cells += [share(known.loc[expected, f"says_{kind}"].astype(bool)),
                          share(known.loc[~expected, f"says_{kind}"].astype(bool))]
            lines.append(f"| {tool} | " + " | ".join(cells) + f" | {int(rows['failed'].sum())} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="benchmarks/results/script_checks")
    parser.add_argument("--yang", help="a clone of github.com/malusamayo/leakage-analysis (its tests are the outside set)")
    parser.add_argument("--work", help="where scripts and raw tool outputs are kept (default: <out>/work)")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args(argv)

    out = Path(args.out)
    work = Path(args.work) if args.work else out / "work"
    scripts = our_scripts(work / "scripts")
    if args.yang:
        scripts += yang_scripts(Path(args.yang))
    tools = [tool for tool in script_tools.TOOLS if script_tools.installed(tool)]
    missing = [tool for tool in script_tools.TOOLS if tool not in tools]
    if missing:
        print("Not installed, left out:", ", ".join(missing))
    runs = run_all(scripts, tools, work / "raw", args.jobs)
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "script_compare_runs.csv", index=False)
    summary = summarise(runs, tools)
    (out / "script_compare_summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
