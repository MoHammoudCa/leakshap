#!/usr/bin/env bash
# The other script tools of the script-check comparison, each in an environment of its own.
# Versions as on PyPI on 6 December 2026. Needs `uv` and `git`.
set -euo pipefail
ROOT="${1:-$HOME/leakbench-tools/script}"
mkdir -p "$ROOT" && cd "$ROOT"

install() {                                     # install <tool> <requirement>
    uv venv --python 3.12 --python-preference only-managed "venv-$1"
    uv pip install --python "venv-$1/bin/python" "$2"
}
install mlguard-lint "mlguard-lint==0.1.1"
install waldean "waldean==0.6.0"
install leaklens "leaklens[cli]==1.3.0"         # an unrelated project that has the name LeakDeflator once had
install demyst "demyst==0.1.0a2"
install reproguard "reproguard==0.5.2"
install ml-code-smell-detector "ml-code-smell-detector==0.1.2"

# Yang et al.'s test files are the outside set. Only the files are read here; their tool is not run.
[ -d yang ] || git clone https://github.com/malusamayo/leakage-analysis yang
git -C yang checkout a7d038b

# The second outside set: the 100 notebooks Yang et al. labelled by hand for their paper.
[ -d crawler ] || git clone https://github.com/malusamayo/GitHubAPI-Crawler crawler
git -C crawler checkout 3aec5fa

# The script check as it was in the first run on outside code, as a package of its own (run from the repository).
REPOSITORY="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
mkdir -p leakdeflator-first-run/script_first_run
git -C "$REPOSITORY" archive 5c80af3 src/leakdeflator/script \
    | tar -x --strip-components=3 -C leakdeflator-first-run/script_first_run

echo "export LEAKBENCH_SCRIPT_TOOLS=$ROOT"
echo "python benchmarks/run_script_compare.py --yang $ROOT/yang --sample $ROOT/crawler"
