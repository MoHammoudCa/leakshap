# Installing the tools for the comparison

The comparison runs six tools next to LeakDeflator. Each lives in its own environment, outside LeakDeflator,
and is found through an environment variable. A tool that is not installed is recorded as "not installed" and
skipped; the rest of the comparison still runs.

| Tool | Version used in the paper | Script | Variables |
| --- | --- | --- | --- |
| Deepchecks | 0.19.1 | `deepchecks.sh` | `LEAKBENCH_DEEPCHECKS_PYTHON` |
| Yang et al. (ASE 2022) | commit `a7d038b`, Pyright fork `e3d7d9c` | `yang.sh` | `LEAKBENCH_YANG_DIR`, `LEAKBENCH_YANG_PYTHON`, `LEAKBENCH_SOUFFLE` |
| LeakageDetector 2.0 | extension 1.1.4 (commit `b296a02`), its pre-built analysis program | `leakagedetector.md` | `LEAKBENCH_LEAKAGEDETECTOR` |
| bioLeak | 0.4.1 (commit `55a2193`) | `bioleak.sh` | `LEAKBENCH_RSCRIPT` |
| leakr and BORG | 0.1.0 (tag `v0.1.0`) and 0.3.1 (tag `v0.3.1`) | `leakr_borg.sh` | `LEAKBENCH_RSCRIPT` |

`leakr_borg.sh` installs into the same R as `bioleak.sh` when given the same folder, so one `LEAKBENCH_RSCRIPT`
serves the three R tools. It uses micromamba when it is installed, and otherwise py-rattler (from pip), which
reaches conda-forge as well.

The scripts were written for Linux (Ubuntu 24.04) and need `git`, `uv`, Node.js 18 or newer, a C++ compiler,
CMake, bison and flex. Each prints the `export` line to add at the end. Then:

```bash
python benchmarks/run_compare.py --config quick            # a few cases, about 5 minutes
python benchmarks/run_compare.py --config paper --jobs 2   # the paper's comparison, about an hour on 2 cores
```

`--bioleak-permutations refit` uses bioLeak's own default permutation test (it refits the model up to 200
times per case: about 30 times slower). The default, `fixed`, shuffles the labels without refitting
(`perm_refit = FALSE`); the permutation test is not used to detect any leak type.

## The script tools

`script_tools.sh` installs the six tools of the script-check comparison from PyPI, each in its own
environment under one folder, and clones Yang et al.'s repository for its test files. It prints the
`export LEAKBENCH_SCRIPT_TOOLS=...` line to add. See "Script checks next to the other script tools" in
`benchmarks/README.md`.
