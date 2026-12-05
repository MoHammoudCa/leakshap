#!/usr/bin/env bash
# Deepchecks 0.19.1 in its own environment. Newer libraries break its imports, so they are pinned:
# NumPy < 2 (np.Inf), pandas < 2.3, scikit-learn < 1.6 (the 'max_error' scorer), category_encoders < 2.7
# (needs scikit-learn's Tags), setuptools < 81 (pkg_resources). LeakDeflator is installed too, for LeakBench.
set -euo pipefail
ROOT="${1:-$HOME/leakbench-tools}"
mkdir -p "$ROOT"
uv venv --python 3.11 --python-preference only-managed "$ROOT/deepchecks"
uv pip install --python "$ROOT/deepchecks/bin/python" deepchecks==0.19.1 "setuptools<81" "scikit-learn<1.6" \
    "category_encoders<2.7" "pandas<2.3" "numpy<2" -e "$(git rev-parse --show-toplevel)"
echo "export LEAKBENCH_DEEPCHECKS_PYTHON=$ROOT/deepchecks/bin/python"
