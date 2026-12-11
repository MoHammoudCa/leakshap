"""The tool comparison: every case, every installed tool, one row per (case, tool).

python benchmarks/run_compare.py --config paper | quick [--jobs N] [--resume] [--bioleak-permutations fixed|refit]
    [--tools leakr,borg]

With --tools, only the named data tools run, on the same cases, and their rows are added to the committed
comparison_runs.csv: the rows of the other tools are kept exactly as they are (checked after writing).
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from leakdeflator import Audit
from leakbench.configs import scenario_name, scenarios
from leakbench.datasets import NAMES, TARGET, dataset
from leakbench.engine import RESULTS, plain
from leakbench.environment import git_state
from leakbench.run import LEAK_NAMES

from . import codegen
from .cases import SPLIT, code_case, data_case
from .categories import found
from .environment import record
from .report import summarise
from .tools import bioleak, borg_, deepchecks_, leakr_
from .tools.yang import StaticTool

CONFIGS = {
    "paper": {"datasets": NAMES, "seeds": 3, "code": True, "delta": True},
    "quick": {"datasets": ["synthetic"], "seeds": 1, "scenarios": [{}, {"dup": "high"}, {"smote": "high"}],
              "code": ["preprocessing_code", "oversampling_code"], "delta": False},
}
PARTIAL = "comparison.partial.jsonl"
# LeakDeflator's findings -> categories (the same vocabulary as the other tools)
LEAKDEFLATOR = {"exact_duplicates": "overlap", "near_duplicates": "overlap", "group_leakage": "group",
                "hidden_groups": "group", "temporal_leakage": "time", "target_proxy": "proxy",
                "oversampling": "oversampling"}
# LeakDeflator's script check -> categories (E2, decided 12 December 2026, fixed before the run): on the script
# cases LeakDeflator also gets the script, as a user would give it, and every rule it reports counts, at either
# of its levels ("found" or "possible"), as every other tool's findings count at any severity.
SCRIPT_RULES = {"S1": "preprocessing", "S2": "preprocessing", "S3": "preprocessing", "S6": "preprocessing",
                "S7": "preprocessing", "S4": "oversampling", "S5": "oversampling", "S11": "multi_test",
                "S12": "group", "S13": "time", "S14": "proxy", "S16": "overlap"}   # any other rule -> "other"
DATA_TOOLS = ["leakdeflator", "deepchecks", "bioleak", "leakr", "borg"]
R_TOOLS = {"bioleak": bioleak, "leakr": leakr_, "borg": borg_}
CODE_TOOLS = ["yang", "leakagedetector"]
SPLIT_LEAKS = ("group", "hidden", "temporal")


def default_out(name: str) -> Path:
    return RESULTS / name / "comparison"


def cases_dir(name: str) -> Path:
    """Case folders are large and rebuilt on demand, so they live outside the committed results."""
    return RESULTS / "_compare_cases" / name


def tasks(config: dict) -> list[tuple]:
    out = []
    for name in config["datasets"]:
        data = dataset(name)
        for leaks in config.get("scenarios") or scenarios(data.task, data.kind):
            for seed in range(config["seeds"]):
                out.append(("data", name, scenario_name(leaks), seed))
    if config.get("code"):
        wanted = config["code"] if isinstance(config["code"], list) else list(codegen.BODIES)
        for item in codegen.all_scripts():
            if item.scenario in wanted:
                out.append(("code", item.scenario, item.dataset, item.variant))
    return out


def key(task: tuple) -> str:
    return "|".join(str(part) for part in task)


def parse_scenario(name: str) -> dict:
    return {} if name == "clean" else dict(part.split(":") for part in name.split("+"))


def script_categories(rules) -> set[str]:
    """The categories of the script check's rules (S1 ... S16), by SCRIPT_RULES."""
    return {SCRIPT_RULES.get(rule, "other") for rule in rules}


def run_leakdeflator(case: Path, meta: dict) -> dict:
    """Detection on the data and split; on a script case (a folder with script.py) the script is given too."""
    start = time.time()
    frame = pd.read_csv(case / "data.csv")
    split = frame.pop(SPLIT)
    if meta.get("time_col"):
        frame[meta["time_col"]] = pd.to_datetime(frame[meta["time_col"]])
    script = case / "script.py"
    audit = Audit.from_files(frame, split=split, target=TARGET, group_col=meta.get("group_col"),
                             time_col=meta.get("time_col"), seed=0,
                             task=meta["task"], script=script if script.exists() else None)
    findings = [f for f in audit.detect() if f.detected]
    reported = sorted({LEAKDEFLATOR[f.leak_type] for f in findings if f.leak_type in LEAKDEFLATOR})
    rules = sorted({linked.finding.rule for linked in audit.script_findings}, key=lambda r: int(r[1:]))
    if rules:
        reported = sorted(set(reported) | script_categories(rules))
    proxy = next((f for f in findings if f.leak_type == "target_proxy"), None)
    return {"status": "ok", "reported": reported, "findings": sorted(f.leak_type for f in findings),
            "script_rules": rules,
            "proxy_columns": sorted(proxy.details.get("flagged", [])) if proxy else [],
            "seconds": round(time.time() - start, 2)}


def run_tool(tool: str, case: Path, meta: dict, permutations: str) -> dict:
    if tool == "leakdeflator":
        return run_leakdeflator(case, meta)
    if tool == "deepchecks":
        ok, why = deepchecks_.available()
        return deepchecks_.run(case) if ok else {"status": why}
    if tool == "bioleak":
        ok, why = bioleak.available()
        return bioleak.run(case, "audit", permutations) if ok else {"status": why}
    if tool in ("leakr", "borg"):
        ok, why = R_TOOLS[tool].available()
        return R_TOOLS[tool].run(case) if ok else {"status": why}
    static = StaticTool(tool)
    ok, why = static.available()
    return static.run(case / "script.py") if ok else {"status": why}


PLANTED_PROXY = "proxy"      # the column LeakBench plants (leakbench.plant)


def strict_proxy(result: dict) -> bool | None:
    """The strict rule: the tool named the planted proxy column itself (not just any column). None when the tool's
    output does not name its flagged columns."""
    if result.get("status") != "ok" or result.get("proxy_columns") is None:
        return None
    return PLANTED_PROXY in result["proxy_columns"]


def case_sha(case: Path) -> str:
    """SHA-256 of the case's data.csv, kept with each row so that a later run can show it used the same rows."""
    return hashlib.sha256((case / "data.csv").read_bytes()).hexdigest()


def run_task(task: tuple, root: Path, permutations: str, delta: bool,
             only: list[str] | None = None) -> tuple[str, list[dict]]:
    kind = task[0]
    if kind == "data":
        _, name, scenario, seed = task
        leaks = parse_scenario(scenario)
        case, meta = data_case(root / key(task).replace("|", "__").replace(":", "-"), name, leaks, seed)
        planted, tools = sorted(leaks), DATA_TOOLS
        base = {"kind": "data", "dataset": name, "scenario": scenario, "seed": seed, "variant": ""}
    else:
        _, scenario, name, variant = task
        item = codegen.script(scenario, name, variant)
        case, meta = code_case(root, item)
        planted, tools = ([scenario] if variant == "leaky" else []), DATA_TOOLS + CODE_TOOLS
        base = {"kind": "code", "dataset": name, "scenario": scenario, "seed": 0, "variant": variant,
                "script_score": meta.get("score")}
    if only:
        tools, delta = [t for t in tools if t in only], False
    sha = case_sha(case)
    rows = []
    for tool in tools:
        result = run_tool(tool, case, meta, permutations)
        reported = set(result.get("reported", []))
        hits = found(planted, reported)
        row = {**base, "tool": tool, "status": result.get("status"), "planted": "+".join(planted),
               "reported": "+".join(sorted(reported)), "any_alarm": bool(reported),
               "found_all": all(hits.values()) if planted else None,
               "seconds": result.get("seconds"),
               "detail": json.dumps({"case_sha256": sha, **{k: v for k, v in result.items()
                                                            if k not in ("status", "reported", "seconds")}},
                                    default=str)}
        for leak, hit in hits.items():
            row[f"found_{leak}"] = hit
        if "proxy" in planted and tool in DATA_TOOLS:
            row["found_proxy_strict"] = strict_proxy(result)
        rows.append(row)
    if kind == "data" and delta and any(leak in leaks for leak in SPLIT_LEAKS):
        ok, why = bioleak.available()
        result = bioleak.run(case, "delta") if ok else {"status": why}
        rows.append({**base, "tool": "bioleak_delta", "status": result.get("status"), "planted": "+".join(planted),
                     "seconds": result.get("seconds"),
                     "detail": json.dumps({k: v for k, v in result.items() if k not in ("status", "seconds")},
                                          default=str)})
    return key(task), rows


def _one_thread():
    from threadpoolctl import threadpool_limits

    _one_thread.limit = threadpool_limits(limits=1)


def merge(existing: pd.DataFrame, added: pd.DataFrame, only: list[str]) -> pd.DataFrame:
    """The committed rows, minus earlier rows of the re-run tools, then the new rows; columns in the old order."""
    kept = existing[~existing["tool"].isin(only)]
    columns = list(existing.columns) + [c for c in added.columns if c not in existing.columns]
    return pd.concat([kept, added], ignore_index=True)[columns]


def check_kept(path: Path, existing: pd.DataFrame, only: list[str], old_text: str) -> None:
    """After writing: every row of the other tools reads back exactly as before. When the file had no rows of the
    added tools, the old file must be the first part of the new one, byte for byte."""
    if not existing["tool"].isin(only).any() and not path.read_text(encoding="utf-8").startswith(old_text):
        raise RuntimeError("adding tools changed the bytes of the committed rows")
    before = existing[~existing["tool"].isin(only)].astype(str).reset_index(drop=True)
    after = pd.read_csv(path, low_memory=False)
    after = after[~after["tool"].isin(only)][list(existing.columns)].astype(str).reset_index(drop=True)
    if not before.equals(after):
        raise RuntimeError("adding tools changed rows of the other tools")


def run_comparison(config_name: str = "quick", out=None, jobs: int = 1, resume: bool = False,
                   permutations: str = "fixed", echo=print, only: list[str] | None = None) -> pd.DataFrame:
    config = CONFIGS[config_name]
    unknown = set(only or []) - set(DATA_TOOLS)
    if unknown:
        raise ValueError(f"--tools takes data tools only: {', '.join(DATA_TOOLS)}; not {', '.join(sorted(unknown))}")
    out = Path(out) if out is not None else default_out(config_name)
    out.mkdir(parents=True, exist_ok=True)
    root = cases_dir(config_name)
    root.mkdir(parents=True, exist_ok=True)
    partial = out / PARTIAL
    if not resume and partial.exists():
        partial.unlink()
    done = {}
    if partial.exists():
        for line in partial.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            done[entry["key"]] = entry["rows"]
    started = time.time()
    git = git_state()       # before this run writes anything into the results folder
    todo = [t for t in tasks(config) if key(t) not in done]
    delta = bool(config.get("delta"))
    with partial.open("a", encoding="utf-8") as handle:
        def keep(task_key, rows):
            rows = [{k: plain(v) for k, v in r.items()} for r in rows]
            done[task_key] = rows
            handle.write(json.dumps({"key": task_key, "rows": rows}) + "\n")
            handle.flush()
            echo(f"{task_key:60s} " + "  ".join(f"{r['tool']}:{r.get('reported') or '-'}" for r in rows))

        if jobs > 1 and len(todo) > 1:
            with ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn"),
                                     initializer=_one_thread) as pool:
                futures = [pool.submit(run_task, t, root, permutations, delta, only) for t in todo]
                for future in as_completed(futures):
                    keep(*future.result())
        else:
            for t in todo:
                keep(*run_task(t, root, permutations, delta, only))
    rows = [r for t in tasks(config) for r in done[key(t)]]
    table = pd.DataFrame(rows)
    path = out / "comparison_runs.csv"
    env = record(config_name, config, jobs, permutations, started, git)
    if only:
        old_text = path.read_text(encoding="utf-8")
        existing = pd.read_csv(path, low_memory=False)
        table = merge(existing, table, only)
        table.to_csv(path, index=False)
        check_kept(path, existing, only, old_text)
        old = json.loads((out / "environment.json").read_text(encoding="utf-8"))
        old.setdefault("tools", {}).update({t: env["tools"][t] for t in only})
        old.setdefault("added", []).append({"tools": only, "git": env.get("git"), "finished": env["finished"],
                                            "minutes": env["minutes"], "jobs": jobs,
                                            "python": env.get("python"), "platform": env.get("platform")})
        env = old
    else:
        table.to_csv(path, index=False)
    (out / "environment.json").write_text(json.dumps(env, indent=1, default=str), encoding="utf-8")
    (out / "comparison_summary.md").write_text(summarise(table, env), encoding="utf-8")
    partial.unlink()        # the finished table replaces it, as in LeakBench
    return table
