"""Leave-one-dataset-out choice of the two tuned thresholds (WP10b plan, W2).

    python benchmarks/run_lodo.py --jobs 2        # writes results/lodo/

Detection only on the development (seeds 0 to 9) and judged (seeds 200 to 209) configurations, then the
choice per held-out dataset, then the judged runs whose detection changes are audited again for coverage.
Needs the six UCI files (LEAKBENCH_DATA) and the committed results/detection/leakbench_runs.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from leakbench import lodo  # noqa: E402


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="run_lodo", description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", default=str(HERE / "results" / "lodo"))
    parser.add_argument("--raw", help="reuse a lodo_raw.csv instead of recording it again")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    raw = lodo.pd.read_csv(args.raw) if args.raw else lodo.record_all(out, jobs=args.jobs)
    table = lodo.write(raw, out)
    print(lodo.requantify(raw, table, HERE / "results" / "detection" / "leakbench_runs.csv", out, jobs=args.jobs))
    print((out / "lodo_summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
