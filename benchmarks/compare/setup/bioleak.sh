#!/usr/bin/env bash
# bioLeak 0.4.1 from GitHub, with R and its packages from conda-forge (micromamba).
set -euo pipefail
ROOT="${1:-$HOME/leakbench-tools}"
mkdir -p "$ROOT" && cd "$ROOT"
micromamba create -y -p "$ROOT/r" -c conda-forge r-base=4.4 r-digest r-generics r-hardhat r-parsnip r-glmnet \
    r-ranger r-fnn r-proc r-jsonlite r-withr r-rann r-cli r-recipes r-rsample
git clone https://github.com/selcukorkmaz/bioLeak
git -C bioLeak checkout 55a2193
"$ROOT/r/bin/R" CMD INSTALL --no-docs bioLeak
echo "export LEAKBENCH_RSCRIPT=$ROOT/r/bin/Rscript"
