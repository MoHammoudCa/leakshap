"""Which leaks, at which strengths, on which datasets: the scenarios and the run configurations."""
from __future__ import annotations


def scenarios(task: str) -> list[dict]:
    base = [
        {},
        {"dup": "high"}, {"group": "high"}, {"proxy": "high"},
        {"dup": "high", "group": "high"},
        {"dup": "high", "proxy": "low"}, {"dup": "low", "proxy": "high"},
        {"group": "high", "proxy": "high"},
    ]
    if task != "regression":
        base += [{"smote": "high"}, {"dup": "high", "group": "high", "smote": "high"}]
    return base


# A configuration fixes everything a run depends on, so its results can be reproduced. "paper" is the
# committed full run, "quick" a smoke test, "tiny" the configuration the tests use.
CONFIGS = {
    "paper": {"datasets": ["breast_cancer", "digits", "diabetes", "synthetic"], "seeds": 5, "n_boot": 200,
              "sweep": True},
    "quick": {"datasets": ["synthetic"], "seeds": 2, "n_boot": 200, "sweep": True},
    "tiny": {"datasets": ["synthetic"], "seeds": 2, "n_boot": 20, "sweep": False,
             "scenarios": [{}, {"dup": "high"}]},
}


def tasks(config: dict) -> list[tuple[str, dict, int]]:
    """Every (dataset, leaks, seed) of a configuration, in the order the results are written."""
    from .datasets import load

    out = []
    for dataset in config["datasets"]:
        task = load(dataset)[2]
        for leaks in config.get("scenarios") or scenarios(task):
            for seed in range(config["seeds"]):
                out.append((dataset, leaks, seed))
    return out


def scenario_name(leaks: dict) -> str:
    return "+".join(f"{k}:{v}" for k, v in sorted(leaks.items())) or "clean"
