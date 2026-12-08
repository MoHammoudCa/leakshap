"""LeakBench: plant leaks of known strength in clean public datasets and check what LeakDeflator reports.

Run from the repository root:  python benchmarks/run_leakbench.py [--config paper | quick] [--jobs N] [--resume]
"""
from . import configs
from .configs import CONFIGS, new_leak_scenarios, scenarios, tasks
from .datasets import load
from .engine import run_config
from .plant import STRENGTH, build, smote
from .report import summarise
from .run import (LEAK_NAMES, NEAR_NOISE_LEVELS, NEW_LEAK_NAMES, PROXY_NOISE, near_sweep, new_leak_sweep, order_spread,
                  proxy_sweep, run_one)

__all__ = ["CONFIGS", "LEAK_NAMES", "NEAR_NOISE_LEVELS", "NEW_LEAK_NAMES", "PROXY_NOISE", "STRENGTH", "build", "configs",
           "load", "near_sweep", "new_leak_scenarios", "new_leak_sweep", "order_spread", "proxy_sweep", "run_config",
           "run_one", "scenarios", "smote", "summarise", "tasks"]
