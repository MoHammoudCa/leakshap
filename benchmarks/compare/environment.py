"""What a comparison run was produced with: LeakBench's record plus every tool's version and run settings."""
from __future__ import annotations

import time

from leakbench import environment

from .tools import bioleak, deepchecks_, yang


def record(config_name: str, config: dict, jobs: int, permutations: str, started: float,
           git: dict | None = None) -> dict:
    """`git` is the state taken when the run started, before the run wrote its own result files."""
    env = environment.record(config_name, {**config, "datasets": list(config["datasets"])}, jobs)
    if git is not None:
        env["git"] = git
    env["tools"] = {
        "deepchecks": deepchecks_.version(),
        "yang": yang.version("yang"),
        "leakagedetector": yang.version("leakagedetector"),
        "bioleak": bioleak.version(),
    }
    env["bioleak_permutations"] = {"fixed": "labels shuffled without refitting (perm_refit = FALSE)",
                                   "refit": "bioLeak's default (refits up to 200 times)"}[permutations]
    env["minutes"] = round((time.time() - started) / 60, 1)
    env["finished"] = environment.now()
    return env
