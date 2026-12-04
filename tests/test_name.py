"""The tool is called LeakDeflator everywhere (step R of the plan).

"LeakDeflator" is the name people read; `leakdeflator` is the package, the import and the commands.
"""
import json
import subprocess
from importlib import metadata
from pathlib import Path

import pytest

from test_audit import _write_case

ROOT = Path(__file__).resolve().parents[1]
OLD = "leak" + "shap"            # spelled in two halves, so this file does not find itself
NEW = "leakdeflator"
TEXT = {".py", ".md", ".toml", ".cff", ".yml", ".yaml", ".txt", ".cfg", ".ini", ".json", ".csv", ".html", ".sh"}

# Left on purpose (Rename plan v1): the changelog's history, an old naming note that WP6 removes (D6), the
# repository address until the repository itself is renamed (D4) and a benchmark line that records which
# package produced those numbers (D5).
ALLOWED_FILES = {"CHANGELOG.md", "paper/novelty_report.md"}


def allowed(line: str) -> bool:
    return (f"github.com/MoHammoudCa/{OLD}" in line
            or line.strip() == f"cd {OLD}"
            or line.startswith(f"Seeds: [0, 1, 2]. {OLD} 0.1.0.dev0"))


def own_install(line: str) -> bool:
    """pip freeze's line for this package names where it was installed from: the repository address or the
    folder it was cloned into, which keep the old name until the repository is renamed (D4)."""
    return f"#egg={NEW}" in line or line.startswith(f"{NEW} @")


def tracked_text_files():
    try:
        listed = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    for name in listed.stdout.splitlines():
        path = ROOT / name
        if path.suffix.lower() in TEXT and path.is_file() and path.stat().st_size < 5_000_000:
            yield name, path


def test_the_distribution_and_its_commands_carry_the_new_name():
    dist = metadata.distribution(NEW)
    scripts = {ep.name: ep.value for ep in dist.entry_points if ep.group == "console_scripts"}
    assert scripts == {NEW: f"{NEW}.cli:main", f"{NEW}-gui": f"{NEW}.__main__:main"}


def test_the_old_name_is_gone():
    left = []
    for name, path in tracked_text_files():
        if name in ALLOWED_FILES:
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            if OLD in line.lower() and not allowed(line):
                left.append(f"{name}:{number}: {line.strip()[:100]}")
    assert left == [], "the old name is still used:\n" + "\n".join(left)


def test_the_files_the_tool_writes_use_the_new_name(tmp_path, monkeypatch):
    from leakdeflator import Audit

    # environment.txt holds pip freeze, whose line for this package depends on how it was installed; in CI it
    # is the clone's address. Use the two forms pip writes, so the test is the same on every machine.
    freeze = (f"-e git+https://github.com/MoHammoudCa/{OLD}.git@b4be332#egg={NEW}\n"
              f"{NEW} @ file:///home/runner/work/{OLD}/{OLD}\nnumpy==2.2.6\n")
    monkeypatch.setattr(f"{NEW}.io.repro.pip_freeze", lambda: freeze)

    case = tmp_path / "case"
    case.mkdir()
    _write_case(case)
    audit = Audit.review(case / "data.csv", split=case / "split.csv", target="y", reported="0.7",
                         reported_metric="auc", predictions=case / "preds.csv", id_col="uid")
    audit.detect()
    audit.quantify(n_boot=0)
    out = tmp_path / "out"
    audit.export(out)
    assert f"from {NEW} import Audit" in (out / "reproduce.py").read_text(encoding="utf-8")
    assert f"{NEW}_version" in json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert (out / "reviewer_report.md").read_text(encoding="utf-8").startswith("# LeakDeflator reviewer report")
    assert f"#egg={NEW}" in (out / "environment.txt").read_text(encoding="utf-8")
    for path in out.rglob("*"):
        if path.is_file() and path.suffix in TEXT and path.parent.name != "inputs":
            for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                assert OLD not in line.lower() or allowed(line) or own_install(line), f"{path.name}: {line}"
