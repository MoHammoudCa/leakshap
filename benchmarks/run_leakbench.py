"""Run LeakBench from the repository root.

    python benchmarks/run_leakbench.py                  # the paper configuration -> benchmarks/results/paper/
    python benchmarks/run_leakbench.py --config quick   # smoke test -> benchmarks/results/quick/ (not committed)
    python benchmarks/run_leakbench.py --jobs 4         # run scenarios in parallel
    python benchmarks/run_leakbench.py --resume         # continue an interrupted run
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from leakbench.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
