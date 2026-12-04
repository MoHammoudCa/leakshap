"""Running a whole configuration and writing its results folder."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .configs import CONFIGS, tasks
from .report import summarise
from .run import proxy_sweep, run_one

RESULTS = Path(__file__).resolve().parents[1] / "results"


def default_out(config_name: str) -> Path:
    """The committed full run goes to results/paper; every other configuration to results/<name>."""
    return RESULTS / config_name


def run_config(config_name: str = "quick", out=None, overrides: dict | None = None, echo=print):
    """Run a configuration and return the table of runs."""
    config = {**CONFIGS[config_name], **(overrides or {})}
    out = Path(out) if out is not None else default_out(config_name)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset, leaks, seed in tasks(config):
        rows.append(run_one(dataset, leaks, seed, config["n_boot"]))
        row = rows[-1]
        echo(f"{row['dataset']:14s} {row['scenario']:40s} seed {row['seed']}  inflation {row['inflation']:+.3f}")
    runs = pd.DataFrame(rows)
    sweep = None
    if config.get("sweep"):
        sweep = pd.DataFrame([r for dataset in config["datasets"]
                              for r in proxy_sweep(dataset, range(config["seeds"]))])
        sweep.to_csv(out / "leakbench_proxy_sweep.csv", index=False)
    runs.to_csv(out / "leakbench_runs.csv", index=False)
    (out / "leakbench_summary.md").write_text(summarise(runs, sweep), encoding="utf-8")
    return runs
