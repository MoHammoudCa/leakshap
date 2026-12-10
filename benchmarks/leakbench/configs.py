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


def new_leak_scenarios(kind: str = "plain") -> list[dict]:
    """The ID, missingness and target-encoding scenarios: each leak weak and strong, its harmless look-alike
    (control), and four combinations. They are kept out of `scenarios`, which the paper run and the tool
    comparison use."""
    resplit = {"temporal": "high"} if kind == "time" else {"group": "high"}
    singles = [{leak: level} for leak in ("id", "missing", "tenc") for level in ("low", "high", "control")]
    return [{}, *singles,
            {"id": "high", "missing": "high", "tenc": "high"},
            {"tenc": "high", **resplit},          # the encoding is rebuilt after the new split
            {"missing": "high", "proxy": "high"},
            {"id": "high", "dup": "high"}]        # copies share a record number, so it is no longer unique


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
    # The new checks. Their rules were set on seeds 0 to 4 ("new_leaks_dev"); "new_leaks" judges them on
    # seeds 100 to 109, which nothing was set on.
    "new_leaks": {"datasets": NAMES, "first_seed": 100, "seeds": 10, "n_boot": 500, "n_repeats": 5,
                  "new_leaks": True},
    "new_leaks_dev": {"datasets": NAMES, "seeds": 5, "n_boot": 200, "new_leaks": True},
    "new_leaks_quick": {"datasets": ["synthetic"], "seeds": 2, "n_boot": 50, "new_leaks": True},
    # The near-copy bar and the regression proxy rule were set on seeds 0 to 9, the seeds of "paper".
    # "detection" is the paper configuration on seeds 200 to 209, which no rule was set on, plus the
    # noise sweep of the near copies.
    "detection": {"datasets": NAMES, "first_seed": 200, "seeds": 10, "n_boot": 500, "n_repeats": 5, "sweep": True,
                  "interactions": True, "checks": True, "near_sweep": True},
    # Dr. Kadry's review (A3; WP10b, W3): the judged runs again with a second model family, linear (Ridge or
    # logistic regression), for both the audit and the truth. Detection does not change.
    "detection_linear": {"datasets": NAMES, "first_seed": 200, "seeds": 10, "n_boot": 500, "n_repeats": 5,
                         "interactions": True, "model": "linear"},
    "linear_quick": {"datasets": ["synthetic"], "seeds": 2, "n_boot": 50, "model": "linear"},
}


def seeds(config: dict) -> range:
    """The seeds of a configuration: `seeds` of them, starting at `first_seed` (0 unless given)."""
    first = config.get("first_seed", 0)
    return range(first, first + config["seeds"])


def scenarios_of(config: dict, data) -> list[dict]:
    if config.get("scenarios"):
        return config["scenarios"]
    return new_leak_scenarios(data.kind) if config.get("new_leaks") else scenarios(data.task, data.kind)


def tasks(config: dict) -> list[tuple[str, dict, int, bool]]:
    """Every (dataset, leaks, seed, natural) of a configuration, in the order the results are written.

    With "interactions", the datasets that have a natural leak are also run with it kept (natural=True).
    """
    out = []
    for name in config["datasets"]:
        data = dataset(name)
        for leaks in scenarios_of(config, data):
            for seed in seeds(config):
                out.append((name, leaks, seed, False))
    if config.get("interactions"):
        for name in [n for n in config["datasets"] if n in NATURAL]:
            for leaks in natural_scenarios(dataset(name).kind):
                for seed in seeds(config):
                    out.append((name, leaks, seed, True))
    return out


def scenario_name(leaks: dict) -> str:
    return "+".join(f"{k}:{v}" for k, v in sorted(leaks.items())) or "clean"


__all__ = ["BUILTIN", "CONFIGS", "natural_scenarios", "new_leak_scenarios", "scenarios", "scenario_name", "seeds",
           "tasks"]
