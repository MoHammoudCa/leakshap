"""Running a whole configuration: in parallel if asked, resumable after an interruption.

Each finished scenario is appended to `runs.partial.jsonl` in the output folder at once. With `resume`,
scenarios already there are skipped. The final tables are built in the configuration's own order, so a
resumed or parallel run writes the same numbers as an uninterrupted one on a single process.
"""
from __future__ import annotations

import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from . import environment
from .checks import check_all, summarise_checks
from .configs import CONFIGS, scenario_name, seeds, tasks
from .report import summarise
from .run import near_sweep, new_leak_sweep, proxy_sweep, run_one

RESULTS = Path(__file__).resolve().parents[1] / "results"
PARTIAL = "runs.partial.jsonl"


def default_out(config_name: str) -> Path:
    """The committed full run goes to results/paper; every other configuration to results/<name>."""
    return RESULTS / config_name


def key(dataset: str, leaks: dict, seed: int, natural: bool = False) -> str:
    return f"{dataset}|{scenario_name(leaks)}|{seed}" + ("|natural" if natural else "")


def plain(value):
    """numpy scalars to Python ones, so a row can be written as JSON and read back unchanged."""
    return value.item() if hasattr(value, "item") else value


_LIMITS = []


def _one_thread():
    """Each worker process computes with one thread: several workers that each start a thread per core
    fight over the cores and run many times slower. The numbers do not change."""
    from threadpoolctl import threadpool_limits

    _LIMITS.append(threadpool_limits(limits=1))


def _run(task, n_boot, n_repeats=0, model="boosting"):
    dataset, leaks, seed, natural = task
    return key(*task), run_one(dataset, leaks, seed, n_boot, natural=natural, n_repeats=n_repeats, model=model)


def run_config(config_name: str = "quick", out=None, jobs: int = 1, resume: bool = False,
               max_tasks: int | None = None, overrides: dict | None = None, echo=print):
    """Run a configuration; return the table of runs, or None when stopped early by `max_tasks`."""
    config = {**CONFIGS[config_name], **(overrides or {})}
    out = Path(out) if out is not None else default_out(config_name)
    out.mkdir(parents=True, exist_ok=True)
    partial = out / PARTIAL
    if not resume and partial.exists():
        partial.unlink()
    done = {}
    if partial.exists():
        for line in partial.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            done[entry["key"]] = entry["row"]
    env = environment.record(config_name, config, jobs)
    env["resumed_with"] = len(done)

    todo = [t for t in tasks(config) if key(*t) not in done]
    if max_tasks is not None:
        todo = todo[:max_tasks]
    with partial.open("a", encoding="utf-8") as handle:
        def keep(task_key, row):
            row = {name: plain(value) for name, value in row.items()}
            done[task_key] = row
            handle.write(json.dumps({"key": task_key, "row": row}) + "\n")
            handle.flush()
            echo(f"{row['dataset']:14s} {row['scenario']:40s} seed {row['seed']}  inflation {row['inflation']:+.3f}")

        if jobs > 1 and len(todo) > 1:
            # spawn, not fork: forking a process that already runs numerical threads can hang it, and
            # spawn is what Windows uses anyway, so every system runs the same way
            with ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn"),
                                     initializer=_one_thread) as pool:
                futures = [pool.submit(_run, t, config["n_boot"], config.get("n_repeats", 0),
                                       config.get("model", "boosting")) for t in todo]
                for future in as_completed(futures):
                    keep(*future.result())
        else:
            for t in todo:
                keep(*_run(t, config["n_boot"], config.get("n_repeats", 0), config.get("model", "boosting")))

    order = [key(*t) for t in tasks(config)]
    if any(k not in done for k in order):
        return None
    runs = pd.DataFrame([done[k] for k in order])
    sweep = None
    if config.get("sweep"):
        sweep = pd.DataFrame([r for dataset in config["datasets"]
                              for r in proxy_sweep(dataset, seeds(config))])
        sweep.to_csv(out / "leakbench_proxy_sweep.csv", index=False)
    new_sweep = None
    if config.get("new_leaks"):
        new_sweep = pd.DataFrame([r for dataset in config["datasets"]
                                  for r in new_leak_sweep(dataset, seeds(config))])
        new_sweep.to_csv(out / "leakbench_new_leak_sweep.csv", index=False)
    near = None
    if config.get("near_sweep"):
        near = pd.DataFrame([r for dataset in config["datasets"] for r in near_sweep(dataset, seeds(config))])
        near.to_csv(out / "leakbench_near_sweep.csv", index=False)
    if config.get("checks"):
        checks = check_all(config["datasets"], seeds(config))
        checks.to_csv(out / "clean_base_checks.csv", index=False)
        (out / "clean_base_checks.md").write_text(summarise_checks(checks), encoding="utf-8")
    runs.to_csv(out / "leakbench_runs.csv", index=False)
    summary = summarise(runs, sweep, new_sweep, near)
    (out / "leakbench_summary.md").write_text(summary, encoding="utf-8")
    env["finished"] = environment.now()
    (out / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    partial.unlink()
    return runs
