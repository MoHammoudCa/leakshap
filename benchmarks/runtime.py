"""How long an audit takes as the number of leaks grows (Dr. Kadry's review, A5; WP10b plan, W5).

    python benchmarks/runtime.py          # writes results/runtime/, about 25 minutes (one process)

On LeakBench's synthetic dataset, leaks are added one at a time in a fixed order, up to the eight that can
occur together on one dataset, and each audit runs with the tool's defaults (2,000 bootstrap samples, 5 seed
repeats), three times. Only the combinations of fixes that change the model (new splits, dropped or rebuilt
columns, removed training rows) need a model fit; row filters reuse the predictions.
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from leakbench.datasets import TARGET  # noqa: E402
from leakbench.plant import build  # noqa: E402

from leakdeflator import Audit  # noqa: E402

ORDER = ("dup", "near", "group", "proxy", "smote", "id", "missing", "tenc")


def one(leaks: dict, seed: int, n_boot: int, n_repeats: int) -> dict:
    built = build("synthetic", leaks, seed)
    started = time.perf_counter()
    audit = Audit.from_files(built.data, split=built.split, target=TARGET, group_col=built.group_col,
                             time_col=built.time_col, seed=seed, task=built.task)
    audit.detect()
    planted = set(built.proxies) | set(built.columns.values())
    audit.confirm_proxies([c for c in audit.flagged_columns() if c in planted])
    result = audit.quantify(n_boot=n_boot, n_repeats=n_repeats)
    game = result.game
    return {"players": len(game.players), "refit_players": sum(k != "test_filter" for k in game.kinds),
            "combinations": 2 ** len(game.players), "model_fits": game.n_model_calls,
            "seconds": time.perf_counter() - started}


def measure(sizes=range(1, len(ORDER) + 1), times: int = 3, n_boot: int = 2000, n_repeats: int = 5) -> pd.DataFrame:
    rows = []
    for size in sizes:
        leaks = {leak: "high" for leak in ORDER[:size]}
        runs = [one(leaks, seed, n_boot, n_repeats) for seed in range(times)]
        rows.append({"leaks_planted": size, "leaks": "+".join(ORDER[:size]),
                     "players": max(r["players"] for r in runs),
                     "refit_players": max(r["refit_players"] for r in runs),
                     "combinations": max(r["combinations"] for r in runs),
                     "model_fits_per_split": max(r["model_fits"] for r in runs),
                     "median_seconds": statistics.median(r["seconds"] for r in runs),
                     "max_seconds": max(r["seconds"] for r in runs)})
    return pd.DataFrame(rows)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="runtime", description=__doc__)
    parser.add_argument("--out", default=str(HERE / "results" / "runtime"))
    parser.add_argument("--times", type=int, default=3)
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table = measure(times=args.times)
    table.to_csv(out / "runtime.csv", index=False)
    header = "| " + " | ".join(table.columns) + " |\n| " + " | ".join("---" for _ in table.columns) + " |\n"
    body = "".join("| " + " | ".join(f"{v:.1f}" if isinstance(v, float) else str(v) for v in row) + " |\n"
                   for row in table.itertuples(index=False))
    (out / "runtime.md").write_text("# Audit run time by number of leaks\n\nSynthetic dataset, tool defaults "
                                    "(2,000 bootstrap samples, 5 seed repeats), three audits per size, one process on a two-core machine.\n\n"
                                    + header + body, encoding="utf-8")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
