import shutil
import subprocess
import sys

from test_audit import _write_case

from leakdeflator import Audit


def run_script(path):
    return subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=600)


def audit_and_export(tmp_path, copy_inputs=False):
    case = _write_case(tmp_path)
    audit = Audit.from_files(case / "data.csv", split=case / "split.csv", target="y", group_col="pid", id_col="uid")
    audit.detect()
    audit.quantify(n_boot=50, n_repeats=0)
    audit.export(tmp_path / "out", copy_inputs=copy_inputs)
    return audit


def test_paths_are_relative_to_the_export_folder(tmp_path):
    audit_and_export(tmp_path)
    script = (tmp_path / "out" / "reproduce.py").read_text()
    assert str(tmp_path) not in script
    assert "HERE / '../" in script


def test_export_still_reproduces_after_moving_everything(tmp_path):
    original = tmp_path / "original"
    original.mkdir()
    audit = audit_and_export(original)
    moved = tmp_path / "moved"
    shutil.move(str(original), str(moved))
    result = run_script(moved / "out" / "reproduce.py")
    assert result.returncode == 0, result.stderr
    assert f"{audit.result.inflation:+.3f}" in result.stdout


def test_copied_inputs_make_the_folder_self_contained(tmp_path):
    original = tmp_path / "original"
    original.mkdir()
    audit = audit_and_export(original, copy_inputs=True)
    assert (original / "out" / "inputs").is_dir()
    alone = tmp_path / "sent_to_editor"
    shutil.move(str(original / "out"), str(alone))
    shutil.rmtree(original)
    result = run_script(alone / "reproduce.py")
    assert result.returncode == 0, result.stderr
    assert f"{audit.result.inflation:+.3f}" in result.stdout
    pipeline = run_script(alone / "safe_pipeline.py")
    assert pipeline.returncode == 0, pipeline.stderr
