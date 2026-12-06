"""Other tools that read scripts for leaks, run next to LeakDeflator's script check.

Each tool is installed in its own environment by `setup/script_tools.sh` and called on one script at a time.
Its findings are mapped to the rules S1 to S16 of the script check, generously: a finding counts for every
rule it could reasonably mean. Findings that are not about leakage (no random_state, no stratify, style) are
left out, so they are not counted against a tool as false alarms.

Every tool reports in two strengths, and its own strongest one is used as "found":

| Tool | found | possible |
| --- | --- | --- |
| LeakDeflator | level "found" | level "possible" |
| mlguard-lint | severity critical | severity warning |
| waldean | flags (confidence at or above its floor) | candidates |
| demyst | severity critical | severity warning |
| reproguard | severity critical or high | lower |
| leaklens | every issue | - |
| ml-code-smell-detector | "Data Leakage Checker" | "Pipeline Checker" |
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

PREPROCESSING = {"S1", "S2", "S3", "S6", "S7", "S8"}      # Yang et al.'s "preprocessing leakage"
OVERLAP = {"S4", "S5", "S9", "S16"}                       # Yang et al.'s "overlap leakage"
MULTI_TEST = {"S11"}                                      # Yang et al.'s "multi-test leakage"
FIRST_RUN = "leakdeflator-first-run"                      # the reader as it was at commit 5c80af3
BEFORE_SPLIT = {"S1", "S2", "S4", "S6", "S7"}             # what "fitted before the split" can mean

MLGUARD = {"MLG001": {"S1", "S2", "S7"}, "MLG002": {"S3", "S4"}, "MLG003": {"S9"}, "MLG004": {"S4"},
           "MLG007": {"S12"}, "MLG008": {"S10"}, "MLG010": {"S11"}, "MLG011": {"S7"}, "MLG012": {"S10"},
           "MLG013": {"S5"}, "MLG014": {"S13"}, "MLG015": {"S14"}, "MLG016": {"S8"}, "MLG018": {"S6", "S7"},
           "MLG020": {"S15"}, "MLG021": {"S16"}}
WALDEAN = {"leakage-fit-before-split": BEFORE_SPLIT | {"S16"}, "leakage-temporal-shuffle": {"S13"},
           "leakage-test-selection": {"S10", "S11"}}
DEMYST = {"preprocessing_leakage": BEFORE_SPLIT | {"S8"}, "presplit_statistics": {"S1", "S6", "S7"},
          "test_in_training": {"S9"}, "test_in_tuning": {"S11"}, "target_leakage": {"S14"},
          "data_contamination": {"S9", "S16"}}
REPROGUARD = {"LEAK001": BEFORE_SPLIT, "LEAK002": {"S14"}, "LEAK003": {"S9"}}
SMELLS = {"Data Leakage Checker": ("found", BEFORE_SPLIT), "Pipeline Checker": ("possible", BEFORE_SPLIT)}

VERSIONS = {"mlguard-lint": "0.1.1", "waldean": "0.6.0", "leaklens": "1.3.0", "demyst": "0.1.0a2",
            "reproguard": "0.5.2", "ml-code-smell-detector": "0.1.2"}
TIMEOUT = 180


@dataclass(frozen=True)
class Flag:
    rules: frozenset        # the rules of the script check this finding could mean
    level: str              # "found" or "possible"
    code: str               # the tool's own name for it
    line: int = 0


def home() -> Path:
    return Path(os.environ.get("LEAKBENCH_SCRIPT_TOOLS", Path.home() / "leakbench-tools" / "script"))


def program(tool: str, name: str | None = None) -> Path:
    return home() / f"venv-{tool}" / "bin" / (name or tool)


def installed(tool: str) -> bool:
    if tool == FIRST_RUN:
        return (home() / FIRST_RUN / "script_first_run" / "__init__.py").exists()
    return tool == "leakdeflator" or program(tool, "python").exists()


def run(command: list, cwd=None) -> str:
    done = subprocess.run([str(c) for c in command], capture_output=True, text=True, timeout=TIMEOUT, cwd=cwd,
                          env={**os.environ, "NO_COLOR": "1", "TERM": "dumb"})
    return done.stdout


def json_part(text: str):
    """The JSON in a tool's output, which may come after a line of warnings."""
    starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
    return json.loads(text[min(starts):]) if starts else None


def leakdeflator(path: Path) -> list[Flag]:
    from leakdeflator.script import check

    return [Flag(frozenset({f.rule}), f.level, f.rule, f.line) for f in check(path)]


def first_run_reader(path: Path) -> list[Flag]:
    """The script check as it was in the first run on outside code, to compare with the reader of today.

    `setup/script_tools.sh` copies `src/leakdeflator/script` of commit 5c80af3 into the tools folder as the
    package `script_first_run`.
    """
    folder = str(home() / FIRST_RUN)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    from script_first_run import check

    return [Flag(frozenset({f.rule}), f.level, f.rule, f.line) for f in check(path)]


def mlguard(path: Path) -> list[Flag]:
    found = json_part(run([program("mlguard-lint"), path, "--format", "json"])) or []
    return [Flag(frozenset(MLGUARD[f["rule_id"]]), "found" if f.get("severity") == "critical" else "possible",
                 f["rule_id"], f.get("line") or 0) for f in found if f.get("rule_id") in MLGUARD]


def waldean(path: Path) -> list[Flag]:
    report = json_part(run([program("waldean"), "check", path, "--format", "json"])) or {}
    flags = []
    for key, level in (("flags", "found"), ("candidates", "possible")):
        flags += [Flag(frozenset(WALDEAN[f["flaw_id"]]), level, f["flaw_id"], f.get("line") or 0)
                  for f in report.get(key, []) if f.get("flaw_id") in WALDEAN]
    return flags


def leaklens(path: Path) -> list[Flag]:
    code = ("import json, sys\n"
            "from leaklens.analyzers.preprocessing import PreprocessingLeakageAnalyzer\n"
            "from leaklens.config import Config\n"
            "issues = PreprocessingLeakageAnalyzer(Config()).analyze_script(open(sys.argv[1]).read())\n"
            "print(json.dumps([(i.details or {}).get('fit_line', 0) for i in issues]))\n")
    lines = json_part(run([program("leaklens", "python"), "-c", code, path])) or []
    return [Flag(frozenset(BEFORE_SPLIT), "found", "preprocessing_leakage", line or 0) for line in lines]


def demyst(path: Path) -> list[Flag]:
    report = json_part(run([program("demyst"), "analyze", path, "--format", "json"])) or {}
    found = (report.get("leakage") or {}).get("violations", [])
    return [Flag(frozenset(DEMYST[v["type"]]), "found" if v.get("severity") == "critical" else "possible",
                 v["type"], v.get("line") or 0) for v in found if v.get("type") in DEMYST]


def reproguard(path: Path) -> list[Flag]:
    with tempfile.TemporaryDirectory() as folder:      # it looks at the folder, so the script gets one of its own
        copy = Path(folder) / path.name
        copy.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
        report = json_part(run([program("reproguard"), "scan", copy, "-o", "-", "-f", "json", "--no-execute"],
                               cwd=folder)) or {}
    return [Flag(frozenset(REPROGUARD[i["code"]]), "found" if i.get("severity") in ("critical", "high") else "possible",
                 i["code"], i.get("line") or 0) for i in report.get("issues", []) if i.get("code") in REPROGUARD]


def smells(path: Path) -> list[Flag]:
    with tempfile.TemporaryDirectory() as folder:
        run([program("ml-code-smell-detector", "ml_smell_detector"), "analyze", path, "--output-dir", folder])
        report = Path(folder) / "analysis_report.csv"
        rows = list(csv.DictReader(report.open(encoding="utf-8"))) if report.exists() else []
    flags = {}
    for row in rows:
        name = row.get("Smell/Checker Name", "")
        if name in SMELLS:
            level, rules = SMELLS[name]
            flags[name] = Flag(frozenset(rules), level, name)
    return list(flags.values())


TOOLS = {"leakdeflator": leakdeflator, FIRST_RUN: first_run_reader, "mlguard-lint": mlguard, "waldean": waldean, "leaklens": leaklens,
         "demyst": demyst, "reproguard": reproguard, "ml-code-smell-detector": smells}


def flags(tool: str, path: Path) -> list[Flag] | None:
    """What a tool says about a script; None when it failed or took too long."""
    try:
        return TOOLS[tool](Path(path))
    except Exception:
        return None


def names(found: list[Flag], rules: set, level: str = "found") -> bool:
    """Does a tool name one of `rules`, at its strongest level or (level "any") at either?"""
    return any(f.rules & rules and (level == "any" or f.level == "found") for f in found)
