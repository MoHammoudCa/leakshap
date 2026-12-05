"""Compare LeakDeflator with Deepchecks, Yang et al.'s analysis, LeakageDetector and bioLeak (WP4b).

    python benchmarks/run_compare.py --config quick
    python benchmarks/run_compare.py --config paper --jobs 2
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from compare.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
