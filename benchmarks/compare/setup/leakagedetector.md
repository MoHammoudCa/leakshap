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

   The bundled Pyright reads a script's imports with the `python` on PATH, so that Python needs the libraries the
   scripts use (imbalanced-learn, scikit-learn). Without them LeakageDetector misses the overlap leak of
   `fit_resample`. The comparison puts the folder of `LEAKBENCH_YANG_PYTHON` (Yang et al.'s environment, which has
   them) first on PATH for both tools; when running the program by hand, activate that environment first.

2. The comparison runs it on every generated script, as the extension does after converting a notebook.
3. Five notebooks (`script.ipynb` in the case folders: one per code-level leak type and one clean twin) are also
   opened in VS Code with the extension, to confirm that it shows the same findings as the program.

## On Windows, and in VS Code

Learned during the VS Code check of 6 December 2026 (5 notebooks, all matching the headless run):

1. **Which folder to give the extension.** `windows-x64.zip` extracts to `windows-x64\windows-2022-build\main`
   (the Linux zip has `main` at its top level). In the extension's **Install** dialog (Data Leakage panel, gear
   icon, **Native**, **Install**), select `windows-2022-build`, the folder that directly contains `main`. The
   extension copies that folder's contents into its storage and expects `main\_internal\pyright` there;
   selecting `windows-x64` or `main` fails with "Starting directory (cwd) …\main\_internal\pyright does not
   exist".
2. **Check that Pyright really installed.** The button runs `npm install pyright-1.1.188.tgz` in that folder.
   If a parent folder has its own `package.json`, npm installs Pyright there instead, and the button still
   reports success. Install it in the right place and check (PowerShell, one line):

   ```powershell
   cd "$env:APPDATA\Code\User\globalStorage\leakage-detector.data-leakage\main\_internal\pyright"; npm.cmd install --prefix . pyright-1.1.188.tgz; Test-Path ".\node_modules\pyright\index.js"
   ```

   It must print `True`. (`npm.cmd` avoids PowerShell's script policy, which can block `npm`.)
3. **A failed run looks like a clean result.** Without Pyright, the analysis reports "Analysis completed in
   0.9 seconds" with every count at 0 and no error; the program prints "Cannot find module …" but exits with
   code 0. A real run takes several seconds. Trust a 0 only after a run of normal length.
4. **Install the notebook's libraries in the Python that VS Code uses.** The analysis infers types from the
   imports. With `imbalanced-learn` missing, the extension reported no leak on the SMOTE notebook; after
   `pip install imbalanced-learn`, it reported the overlap leak. The comparison's headless run had the
   libraries installed.
