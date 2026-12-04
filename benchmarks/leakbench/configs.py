"""Which leaks, at which strengths, on which datasets: the scenarios and the run configurations."""
from __future__ import annotations

from .datasets import BUILTIN, NAMES, NATURAL, dataset


def scenarios(task: str, kind: str = "plain") -> list[dict]:
    """The scenarios of a dataset of this task and kind ("plain", "entity" or "time")."""
    if kind == "time":
        base = [
            {},
            {"dup": "high"}, {"near": "high"}, {"temporal": "high"}, {"proxy": "high"},
            {"temporal": "high", "dup": "high"}, {"temporal": "high", "proxy": "high"},
            {"dup": "high", "proxy": "low"},
        ]
    elif kind == "entity":
        base = [
            {},
            {"dup": "high"}, {"near": "high"}, {"group": "high"}, {"hidden": "high"}, {"proxy": "high"},
            {"dup": "high", "group": "high"}, {"group": "high", "proxy": "high"},
            {"hidden": "high", "proxy": "high"},
        ]
    else:
        base = [
            {},
            {"dup": "high"}, {"near": "high"}, {"group": "high"}, {"proxy": "high"},
            {"dup": "high", "group": "high"},
            {"dup": "high", "proxy": "low"}, {"dup": "low", "proxy": "high"},
            {"group": "high", "proxy": "high"},
        ]
    if task != "regression":
        base += [{"smote": "high"}, {"dup": "high", "group": "high", "smote": "high"}]
    return base


def natural_scenarios(kind: str) -> list[dict]:
    """Interaction experiment: scenarios run on the natural-leak variant (the natural leak kept)."""
    second = {"entity": {"group": "high"}, "time": {"temporal": "high"}}.get(kind, {"group": "high"})
    return [{}, {"dup": "high"}, second]


# A configuration fixes everything a run depends on, so its results can be reproduced. "paper" is the
# committed full run (WP4 plan, decision D7), "quick" a smoke test, "tiny" the configuration the tests use.
CONFIGS = {
    "paper": {"datasets": NAMES, "seeds": 10, "n_boot": 500, "n_repeats": 5, "sweep": True, "interactions": True,
              "checks": True},
    "quick": {"datasets": ["synthetic"], "seeds": 2, "n_boot": 200, "sweep": True},
    "tiny": {"datasets": ["synthetic"], "seeds": 2, "n_boot": 20, "sweep": False,
             "scenarios": [{}, {"dup": "high"}]},
}


def tasks(config: dict) -> list[tuple[str, dict, int, bool]]:
    """Every (dataset, leaks, seed, natural) of a configuration, in the order the results are written.

    With "interactions", the datasets that have a natural leak are also run with it kept (natural=True).
    """
    out = []
    for name in config["datasets"]:
        data = dataset(name)
        for leaks in config.get("scenarios") or scenarios(data.task, data.kind):
            for seed in range(config["seeds"]):
                out.append((name, leaks, seed, False))
    if config.get("interactions"):
        for name in [n for n in config["datasets"] if n in NATURAL]:
            for leaks in natural_scenarios(dataset(name).kind):
                for seed in range(config["seeds"]):
                    out.append((name, leaks, seed, True))
    return out


def scenario_name(leaks: dict) -> str:
    return "+".join(f"{k}:{v}" for k, v in sorted(leaks.items())) or "clean"


__all__ = ["BUILTIN", "CONFIGS", "natural_scenarios", "scenarios", "scenario_name", "tasks"]
