"""Small, deterministic file formats shared by CLI and web."""

import csv
import hashlib
import json
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SPLIT = DATA / "splits"
# Reproduce a run without overwriting shipped weights, frozen settings or scores.
EXPERIMENT = Path(os.environ.get("FLAIR_OUTPUT", ROOT)).resolve()
RUN = EXPERIMENT / "runs"
RESULT = EXPERIMENT / "results"
WEIGHT = EXPERIMENT / "weights"


def config(path=None):
    return yaml.safe_load(Path(path or ROOT / "configs/default.yaml").read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest_csv(path):
    """Hash a CSV independently of CRLF/LF conversion by editors and archives."""
    data = Path(path).read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_text())


def save(path, obj):
    # Atomically publish files that may be read by the browser.
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def table(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))
