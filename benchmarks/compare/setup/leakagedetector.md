# LeakageDetector 2.0

The VS Code extension (marketplace version 1.1.4; source github.com/SE4AIResearch/DataLeakage_JupyterNotebook_Fall2024,
commit `b296a02`) runs a pre-built analysis program: `main <file.py> -o`, the same command line as Yang et al.'s
tool (`src/data/Button/_native.ts`). The program is downloaded from leakage-detector.vercel.app/download.

1. Download the Linux zip, extract it, and point `LEAKBENCH_LEAKAGEDETECTOR` at the `main` program inside.
2. The comparison runs it on every generated script, as the extension does after converting a notebook.
3. Five notebooks (`script.ipynb` in the case folders: one per code-level leak type and one clean twin) are also
   opened in VS Code with the extension, to confirm that it shows the same findings as the program.
