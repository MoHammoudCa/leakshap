"""Command line: python benchmarks/run_leakbench.py --config paper | quick [--jobs N] [--resume]."""
from __future__ import annotations

import argparse

from .configs import CONFIGS
from .engine import default_out, run_config


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="run_leakbench", description=__doc__)
    parser.add_argument("--config", choices=sorted(CONFIGS), default="paper",
                        help="paper: the committed full run (results/paper); quick: a smoke test (results/quick)")
    parser.add_argument("--quick", action="store_true", help="same as --config quick")
    parser.add_argument("--out", help="output folder (default: results/<config>)")
    parser.add_argument("--jobs", type=int, default=1, help="scenarios run in parallel (default 1)")
    parser.add_argument("--resume", action="store_true", help="skip scenarios an interrupted run already finished")
    parser.add_argument("--seeds", type=int, help="override the configuration's number of seeds")
    parser.add_argument("--n-boot", type=int, help="override the configuration's bootstrap rounds")
    args = parser.parse_args(argv)
    name = "quick" if args.quick else args.config
    overrides = {k: v for k, v in (("seeds", args.seeds), ("n_boot", args.n_boot)) if v is not None}
    runs = run_config(name, out=args.out, jobs=args.jobs, resume=args.resume, overrides=overrides)
    out = args.out or default_out(name)
    print(f"\n{len(runs)} audits written to {out}")
    print((__import__("pathlib").Path(out) / "leakbench_summary.md").read_text(encoding="utf-8"))
