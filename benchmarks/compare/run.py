"""The tool comparison: every case, every installed tool, one row per (case, tool).

python benchmarks/run_compare.py --config paper | quick [--jobs N] [--resume] [--bioleak-permutations fixed|refit]
"""
from __future__ import annotations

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
from .tools import bioleak, deepchecks_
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
DATA_TOOLS = ["leakdeflator", "deepchecks", "bioleak"]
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


def run_leakdeflator(case: Path, meta: dict) -> dict:
    start = time.time()
    frame = pd.read_csv(case / "data.csv")
    split = frame.pop(SPLIT)
    if meta.get("time_col"):
        frame[meta["time_col"]] = pd.to_datetime(frame[meta["time_col"]])
    audit = Audit.from_files(frame, split=split, target=TARGET, group_col=meta.get("group_col"),
                             time_col=meta.get("time_col"), seed=0,
                             task=meta["task"])
    findings = [f for f in audit.detect() if f.detected]
    reported = sorted({LEAKDEFLATOR[f.leak_type] for f in findings if f.leak_type in LEAKDEFLATOR})
    return {"status": "ok", "reported": reported, "findings": sorted(f.leak_type for f in findings),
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
    static = StaticTool(tool)
    ok, why = static.available()
    return static.run(case / "script.py") if ok else {"status": why}


def run_task(task: tuple, root: Path, permutations: str, delta: bool) -> tuple[str, list[dict]]:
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
    rows = []
    for tool in tools:
        result = run_tool(tool, case, meta, permutations)
        reported = set(result.get("reported", []))
        hits = found(planted, reported)
        row = {**base, "tool": tool, "status": result.get("status"), "planted": "+".join(planted),
               "reported": "+".join(sorted(reported)), "any_alarm": bool(reported),
               "found_all": all(hits.values()) if planted else None,
               "seconds": result.get("seconds"), "detail": json.dumps(
                   {k: v for k, v in result.items() if k not in ("status", "reported", "seconds")}, default=str)}
        for leak, hit in hits.items():
            row[f"found_{leak}"] = hit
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


def run_comparison(config_name: str = "quick", out=None, jobs: int = 1, resume: bool = False,
                   permutations: str = "fixed", echo=print) -> pd.DataFrame:
    config = CONFIGS[config_name]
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
                futures = [pool.submit(run_task, t, root, permutations, delta) for t in todo]
                for future in as_completed(futures):
                    keep(*future.result())
        else:
            for t in todo:
                keep(*run_task(t, root, permutations, delta))
    rows = [r for t in tasks(config) for r in done[key(t)]]
    table = pd.DataFrame(rows)
    table.to_csv(out / "comparison_runs.csv", index=False)
    env = record(config_name, config, jobs, permutations, started, git)
    (out / "environment.json").write_text(json.dumps(env, indent=1, default=str), encoding="utf-8")
    (out / "comparison_summary.md").write_text(summarise(table, env), encoding="utf-8")
    partial.unlink()        # the finished table replaces it, as in LeakBench
    return table
