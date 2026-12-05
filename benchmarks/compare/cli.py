"""Command line: python benchmarks/run_compare.py --config paper | quick [--jobs N] [--resume]
[--bioleak-permutations fixed | refit]. The tools are found through the environment variables listed in
benchmarks/compare/setup/README.md; a tool that is not installed is recorded as such and skipped."""
from __future__ import annotations

import argparse

from .run import CONFIGS, default_out, run_comparison


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="run_compare", description=__doc__)
    parser.add_argument("--config", choices=sorted(CONFIGS), default="paper",
                        help="paper: the committed comparison (results/paper/comparison); quick: a short check")
    parser.add_argument("--out", help="output folder (default: results/<config>/comparison)")
    parser.add_argument("--jobs", type=int, default=1, help="cases run in parallel (default 1)")
    parser.add_argument("--resume", action="store_true", help="skip cases an interrupted run already finished")
    parser.add_argument("--bioleak-permutations", choices=["fixed", "refit"], default="fixed",
                        help="fixed: shuffle labels without refitting (fast, the default); "
                             "refit: bioLeak's own default, about 30 times slower")
    args = parser.parse_args(argv)
    table = run_comparison(args.config, out=args.out, jobs=args.jobs, resume=args.resume,
                           permutations=args.bioleak_permutations)
    out = args.out or default_out(args.config)
    print(f"\n{len(table)} rows written to {out}")
    print((__import__("pathlib").Path(out) / "comparison_summary.md").read_text(encoding="utf-8"))
