# LeakageDetector 2.0

The VS Code extension (marketplace version 1.1.4; source github.com/SE4AIResearch/DataLeakage_JupyterNotebook_Fall2024,
commit `b296a02`) runs a pre-built analysis program: `main <file.py> -o`, the same command line as Yang et al.'s
tool (`src/data/Button/_native.ts`). The program is a bundle of Yang et al.'s analysis (Python 3.8, its Pyright fork
and the compiled Datalog rules), downloaded from leakage-detector.vercel.app/download.

Files used in the paper (downloaded 5 December 2026):

| File | SHA-256 |
| --- | --- |
| `linux-x64.zip` | `daff19b462f8685925e28fff023d7d2ea1718b7598962112b61fc6feb1bac1fd` |
| `windows-x64.zip` | `5c8c628e4b8102985fa27bcc75d3eb7091074551c65287fe48a29e20522d8e28` |

1. Extract `linux-x64.zip` and install the bundled Pyright exactly as the extension's "Install" button does
   (`src/data/Button/LeakageProgramInstaller.ts`):

   ```bash
   unzip linux-x64.zip -d leakagedetector
   (cd leakagedetector/main/_internal/pyright && npm install pyright-1.1.188.tgz)
   export LEAKBENCH_LEAKAGEDETECTOR=$PWD/leakagedetector/main/main
   ```

2. The comparison runs it on every generated script, as the extension does after converting a notebook.
3. Five notebooks (`script.ipynb` in the case folders: one per code-level leak type and one clean twin) are also
   opened in VS Code with the extension, to confirm that it shows the same findings as the program.
