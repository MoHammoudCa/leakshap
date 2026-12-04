"""What a results folder was produced with: versions, commit, configuration, data fingerprints and times."""
from __future__ import annotations

import hashlib
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import pandas as pd

from .datasets import SOURCES, load

PACKAGES = ["leakdeflator", "numpy", "pandas", "scikit-learn", "scipy"]
REPO = Path(__file__).resolve().parents[2]


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def git_state() -> dict:
    """The commit the code came from, and whether the working copy had uncommitted changes."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    try:
        return {"commit": git("rev-parse", "HEAD"), "uncommitted_changes": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "uncommitted_changes": None}


def data_fingerprint(name: str) -> str:
    """SHA-256 of a dataset: of its source file for the UCI datasets, else of the data as loaded."""
    if name in SOURCES:
        return SOURCES[name].sha256
    X, y, task = load(name)
    digest = hashlib.sha256()
    digest.update(pd.util.hash_pandas_object(X, index=True).to_numpy().tobytes())
    digest.update(pd.util.hash_pandas_object(pd.Series(y), index=True).to_numpy().tobytes())
    digest.update(task.encode())
    return digest.hexdigest()


def record(config_name: str, config: dict, jobs: int) -> dict:
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "config_name": config_name,
        "config": config,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": versions,
        "git": git_state(),
        "datasets_sha256": {name: data_fingerprint(name) for name in config["datasets"]},
        "jobs": jobs,
        "started": now(),
        "finished": None,
    }
