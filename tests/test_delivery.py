"""Delivery checks: readiness report, launchers, packaging and CLI wiring."""

import subprocess
import sys
from pathlib import Path

import pytest

from src import common, doctor, package

ROOT = Path(__file__).resolve().parents[1]


def test_digest_csv_ignores_line_endings(tmp_path):
    crlf = tmp_path / "a.csv"
    lf = tmp_path / "b.csv"
    crlf.write_bytes(b"id,value\r\n1,2\r\n")
    lf.write_bytes(b"id,value\n1,2\n")
    assert common.digest_csv(crlf) == common.digest_csv(lf)
    assert common.digest_csv(crlf) == common.digest(crlf)


def test_doctor_reports_ready():
    rows, ready = doctor.collect()
    assert ready is True
    status = {name: state for state, name, _ in rows}
    for name in doctor.CRITICAL:
        assert status[name] == "OK", name
    # The smoke test must have run a real model, not only checked file names.
    assert any(name == "推理自检" and state == "OK" for state, name, _ in rows)


def test_launchers_and_makefile_exist():
    for name in package.LAUNCHERS:
        path = ROOT / name
        assert path.is_file(), name
        assert "src serve" in path.read_text(encoding="utf-8", errors="ignore")
    makefile = ROOT / "Makefile"
    assert makefile.is_file()
    text = makefile.read_text(encoding="utf-8")
    for target in ("doctor", "verify", "test", "serve", "package"):
        assert target + ":" in text


def test_package_sources_are_portable():
    files = package.sources()
    names = [name for _, name in files]
    assert "README.md" in names and "requirements.txt" in names
    assert "Makefile" in names
    assert any(name.endswith("启动演示.command") for name in names)
    assert any(name.endswith("启动演示.bat") for name in names)
    assert any(name.startswith("weights/") for name in names)
    assert any(name.startswith("src/") for name in names)
    assert not any(
        "data/raw" in name or ".venv" in name or "__pycache__" in name for name in names
    )


def test_package_requires_a_launcher(tmp_path, monkeypatch):
    monkeypatch.setattr(package, "ROOT", tmp_path)
    with pytest.raises(FileNotFoundError):
        package.sources()


def test_cli_exposes_all_commands():
    out = subprocess.run(
        [sys.executable, "-m", "src", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert out.returncode == 0, out.stderr
    for command in ("prepare", "train", "validate", "freeze", "evaluate", "export",
                    "verify", "doctor", "package", "predict", "serve"):
        assert command in out.stdout
