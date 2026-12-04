"""LeakBench: plant leaks of known strength in clean public datasets and check what LeakDeflator reports.

Run from the repository root:  python benchmarks/run_leakbench.py [--config paper | quick] [--jobs N] [--resume]
"""
from .configs import CONFIGS, scenarios, tasks
from .datasets import load
from .engine import run_config
from .plant import STRENGTH, build, smote
from .report import summarise
from .run import LEAK_NAMES, PROXY_NOISE, order_spread, proxy_sweep, run_one

__all__ = ["CONFIGS", "LEAK_NAMES", "PROXY_NOISE", "STRENGTH", "build", "load", "order_spread", "proxy_sweep",
           "run_config", "run_one", "scenarios", "smote", "summarise", "tasks"]
