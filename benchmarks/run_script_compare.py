"""Run LeakDeflator's script check and the other script tools on the same scripts.

    python benchmarks/run_script_compare.py --out benchmarks/results/script_checks --yang ~/leakbench-tools/yang

Three sets of scripts:

- "ours": the 84 scripts of `compare/script_cases.py`. The rules were written against them, so this set
  shows coverage, not accuracy.
- "paper": the 28 scripts of the paper's tool comparison (`compare/codegen.py`).
- "yang": the test files of Yang et al.'s tool (real notebooks, with the leaks its authors expect), read from
  a clone of their repository. The first run on them was the judgement of 6 December 2026; the reader was
  then changed because of them, so they are development material now.
- "sample": the 100 notebooks Yang et al. labelled by hand for their paper (`--sample`, a clone of
  github.com/malusamayo/GitHubAPI-Crawler). Fixed as the second outside set before the reader was changed
  (`results/script_checks/second_set_rules.md`).

Tools that are not installed are left out (see `compare/setup/script_tools.sh`).
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from compare import codegen, script_cases, script_tools  # noqa: E402
from compare.script_tools import MULTI_TEST, OVERLAP, PREPROCESSING, Flag, names  # noqa: E402

KINDS = {"preprocessing": PREPROCESSING, "overlap": OVERLAP, "multi": MULTI_TEST}
REPORTED = "Yang et al. (their own run)"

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


def sample_labels(repository: Path) -> dict[str, dict]:
    """The hand labels of Yang et al.'s 100 sampled notebooks: name -> preprocessing, overlap, multi.

    A label that starts with "Y" is a leak; "N" and an empty label (a notebook with no model) are none.
    """
    labels = {}
    with (repository / "evaluation_materials" / "ground-truth.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.reader(file))
    for row in rows[1:]:
        labels[sample_name(row[0])] = {kind: row[i].strip().upper().startswith("Y")
                                       for kind, i in (("preprocessing", 2), ("overlap", 3), ("multi", 4))}
    return labels


def sample_name(listed: str) -> str:
    """GitHub-data/notebooks/2021-09-05/nb_1244.py -> 2021-09-05-nb_1244, the name inside the archive."""
    day, name = Path(listed).parts[-2:]
    return f"{day}-{Path(name).stem}"


def sample_scripts(repository: Path, folder: Path) -> list[dict]:
    """The 100 notebooks as Python files every tool can read. Their .html twins are not opened."""
    from leakdeflator.script import read

    labels = sample_labels(repository)
    target = folder / "sample"
    target.mkdir(parents=True, exist_ok=True)
    out = []
    with zipfile.ZipFile(repository / "evaluation_materials" / "sample-notebooks.zip") as archive:
        for member in sorted(archive.namelist()):
            name = Path(member).stem
            if not member.endswith(".ipynb") or name not in labels:
                continue
            notebook = target / f"{name}.ipynb"
            notebook.write_bytes(archive.read(member))
            try:
                text, unreadable = read(notebook).text, False
                ast.parse(text)
            except Exception:                   # not a notebook, or a cell that does not parse
                text, unreadable = "", True
            path = target / f"{name}.py"
            path.write_text(text, encoding="utf-8")
            out.append({"set": "sample", "name": name, "path": path, "text": None, "unreadable": unreadable,
                        **labels[name]})
    return out


def reported_by_yang(repository: Path, scripts: list[dict]) -> pd.DataFrame:
    """What Yang et al.'s own tool said about the sample, from the results they published with it."""
    said = {}
    with (repository / "evaluation_materials" / "analysis-result.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            said[sample_name(row["nb"])] = row
    rows = []
    for script in scripts:
        if script["set"] != "sample":
            continue
        theirs = said.get(script["name"])
        row = {k: v for k, v in script.items() if k not in ("path", "text")}
        row.update(tool=REPORTED, failed=theirs is None, found="", possible="")
        for kind, column in (("preprocessing", "pre"), ("overlap", "overlap"), ("multi", "multi")):
            row[f"says_{kind}"] = row[f"says_{kind}_any"] = bool(theirs) and theirs[column] == "True"
        rows.append(row)
    return pd.DataFrame(rows)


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
        row.update(tool=tool, failed=found is None or bool(script.get("unreadable")))
        found = found or []
        row["found"] = " ".join(sorted({f.code for f in found if f.level == "found"}))
        row["possible"] = " ".join(sorted({f.code for f in found if f.level == "possible"}))
        if script["set"] in ("yang", "sample"):
            for kind, rules in KINDS.items():
                if kind == "multi" and script["set"] == "yang":
                    continue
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
            ("ours", "The development scripts", "LeakDeflator's rules were written against these scripts, so its "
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
    part = runs[runs["set"] == "sample"]
    if not part.empty:
        listed = [*tools, REPORTED] if REPORTED in set(part["tool"]) else tools
        unreadable = int(part.drop_duplicates("name")["unreadable"].sum())
        lines += ["## The notebooks Yang et al. labelled by hand", "",
                  "The second outside set, fixed before the reader was changed. Hit: a labelled leak is named. "
                  "False alarm: a leak is named where the label says none. "
                  f"{unreadable} notebooks did not parse as Python after conversion and count as nothing named for every tool.", ""]
        for level, suffix in (("Found level", ""), ("Found or possible", "_any")):
            lines += [f"{level}:", "",
                      "| Tool | Preprocessing: hits | false alarms | Overlap: hits | false alarms "
                      "| Multi-test: hits | false alarms | Failed |",
                      "| --- | --- | --- | --- | --- | --- | --- | --- |"]
            for tool in listed:
                rows = part[part["tool"] == tool]
                cells = []
                for kind in KINDS:
                    expected = rows[kind].astype(bool)
                    cells += [share(rows.loc[expected, f"says_{kind}{suffix}"].astype(bool)),
                              share(rows.loc[~expected, f"says_{kind}{suffix}"].astype(bool))]
                lines.append(f"| {tool} | " + " | ".join(cells) + f" | {int(rows['failed'].sum())} |")
            lines.append("")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="benchmarks/results/script_checks")
    parser.add_argument("--yang", help="a clone of github.com/malusamayo/leakage-analysis (its tests are the outside set)")
    parser.add_argument("--sample", help="a clone of github.com/malusamayo/GitHubAPI-Crawler (the second outside set)")
    parser.add_argument("--leave-out", nargs="*", default=[], metavar="NAME",
                        help="notebooks of the sample that are copies of a test file (rule 7 of second_set_rules.md)")
    parser.add_argument("--work", help="where scripts and raw tool outputs are kept (default: <out>/work)")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args(argv)

    out = Path(args.out)
    work = Path(args.work) if args.work else out / "work"
    scripts = our_scripts(work / "scripts")
    if args.yang:
        scripts += yang_scripts(Path(args.yang))
    if args.sample:
        scripts += [s for s in sample_scripts(Path(args.sample), work / "scripts") if s["name"] not in args.leave_out]
    tools = [tool for tool in script_tools.TOOLS if script_tools.installed(tool)]
    missing = [tool for tool in script_tools.TOOLS if tool not in tools]
    if missing:
        print("Not installed, left out:", ", ".join(missing))
    runs = run_all(scripts, tools, work / "raw", args.jobs)
    if args.sample:
        runs = pd.concat([runs, reported_by_yang(Path(args.sample), scripts)], ignore_index=True)
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "script_compare_runs.csv", index=False)
    summary = summarise(runs, tools)
    (out / "script_compare_summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
