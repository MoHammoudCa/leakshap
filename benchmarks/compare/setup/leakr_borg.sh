#!/usr/bin/env bash
# leakr 0.1.0 and BORG 0.3.1 from their GitHub tags (the CRAN versions), with R 4.4 and their dependencies from
# conda-forge. Installs into the same R as bioleak.sh when ROOT is the same, so one LEAKBENCH_RSCRIPT serves all
# three R tools. Uses micromamba if it is installed, otherwise py-rattler (pip), which reaches conda-forge too.
set -euo pipefail
ROOT="${1:-$HOME/leakbench-tools}"
mkdir -p "$ROOT" && cd "$ROOT"
PACKAGES="r-base=4.4 r-rcpp r-jsonlite r-digest r-ggplot2 r-data.table r-htmltools r-openxlsx r-readxl r-stringr \
r-arrow r-workflows compilers make"
if [ ! -x "$ROOT/r/bin/Rscript" ]; then
    if command -v micromamba >/dev/null; then
        micromamba create -y -p "$ROOT/r" -c conda-forge $PACKAGES
    else
        python3 -m venv "$ROOT/rattler-venv"
        "$ROOT/rattler-venv/bin/pip" install -q py-rattler
        "$ROOT/rattler-venv/bin/python" - "$ROOT/r" $PACKAGES <<'EOF'
import asyncio, sys
from rattler import Platform, VirtualPackage, install, solve
prefix, specs = sys.argv[1], [s.replace("=", " ", 1) if "=" in s else s for s in sys.argv[2:]]
async def main():
    records = await solve(sources=["conda-forge"], specs=specs, platforms=[Platform.current(), Platform("noarch")],
                          virtual_packages=[v.into_generic() for v in VirtualPackage.detect()])
    await install(records, target_prefix=prefix)
asyncio.run(main())
EOF
    fi
fi
export PATH="$ROOT/r/bin:$PATH"     # the compilers that R's Makeconf names live there
[ -d leakr ] || git clone https://github.com/cherylisabella/leakr
git -C leakr checkout v0.1.0
[ -d BORG ] || git clone https://github.com/gcol33/BORG
git -C BORG checkout v0.3.1
R CMD INSTALL --no-docs leakr
R CMD INSTALL --no-docs BORG
echo "export LEAKBENCH_RSCRIPT=$ROOT/r/bin/Rscript"
