#!/usr/bin/env bash
# Yang et al.'s static analysis, built as its README describes, without Docker:
# Python 3.8 (the authors' version), Souffle 2.4.1 compiled from source, and their Pyright fork.
set -euo pipefail
ROOT="${1:-$HOME/leakbench-tools}"
mkdir -p "$ROOT" && cd "$ROOT"
git clone https://github.com/malusamayo/leakage-analysis yang
git -C yang checkout a7d038b
git -C yang submodule update --init --recursive            # pyright fork, e3d7d9c
uv venv --python 3.8 --python-preference only-managed y38
uv pip install --python y38/bin/python -r yang/requirements.txt
# Souffle (not on conda-forge for Linux; the Ubuntu PPA in the tool's Dockerfile also works where reachable)
git clone --depth 1 --branch 2.4.1 https://github.com/souffle-lang/souffle
cmake -S souffle -B souffle/build -DCMAKE_BUILD_TYPE=Release -DSOUFFLE_ENABLE_TESTING=OFF -DSOUFFLE_USE_SQLITE=OFF \
      -DCMAKE_INSTALL_PREFIX="$ROOT/souffle-bin"
cmake --build souffle/build -j"$(nproc)" && cmake --install souffle/build
(cd yang/pyright && npm install && cd packages/pyright && npm run build)
echo "export LEAKBENCH_YANG_DIR=$ROOT/yang LEAKBENCH_YANG_PYTHON=$ROOT/y38/bin/python LEAKBENCH_SOUFFLE=$ROOT/souffle-bin/bin"
