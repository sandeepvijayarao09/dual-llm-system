"""scripts/make_anonymous_mirror.sh — the review mirror carries no identities."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "make_anonymous_mirror.sh"
IDENTIFYING = re.compile(rb"sandeep|vijayarao|zichen|yalin|northeastern|khoury", re.I)


@pytest.mark.skipif(not (shutil.which("bash") and shutil.which("perl") and shutil.which("git")),
                    reason="needs bash, perl and git")
def test_mirror_has_no_names_history_or_paper(tmp_path):
    out = tmp_path / "mirror"
    run = subprocess.run([str(SCRIPT), str(out)], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    assert not (out / ".git").exists()
    assert not (out / "paper").exists() and not (out / "presentation.html").exists()
    assert (out / "router" / "models" / "router_v1.joblib").exists()
    for f in out.rglob("*"):
        if f.is_file():
            assert not IDENTIFYING.search(f.read_bytes()), f
    report = Path(str(out) + ".report.txt").read_text()
    assert "README.md" in report and "OK:" in report


def test_mirror_refuses_a_non_empty_output(tmp_path):
    (tmp_path / "x").write_text("keep me")
    run = subprocess.run([str(SCRIPT), str(tmp_path)], capture_output=True, text=True)
    assert run.returncode == 1 and (tmp_path / "x").read_text() == "keep me"
