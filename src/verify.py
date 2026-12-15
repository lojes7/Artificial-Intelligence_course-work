"""Check exported metrics from counts, split provenance, weights and model parity."""

import base64
import math
from collections import defaultdict

import cv2
import numpy as np
from fastapi.testclient import TestClient

from .api import app_factory
from .common import RESULT, RUN, SPLIT, WEIGHT, digest, digest_csv, load, read
from .inference import Predictor
from .study import CV, JOBS, MAIN


def verify_table(folder, expected, score):
    # Recompute Dice and IoU independently from per-slice pixel counts.
    counts = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    items = read(folder / "slices.csv")
    assert len(items) == len(expected)
    with np.load(folder / "masks.npz") as archive:
        area = np.unpackbits(archive["masks"], axis=-1, count=int(archive["width"])).sum(
            axis=(1, 2)
        )
        assert archive["ids"].tolist() == [int(r["id"]) for r in expected]
    for i, (a, b) in enumerate(zip(items, expected, strict=True)):
        assert (a["id"], a["patient"], a["slice"]) == (b["id"], b["patient"], b["slice"])
        tp, fp, fn = (int(a[k]) for k in ("tp", "fp", "fn"))
        assert tp + fn == int(b["area"])
        assert tp + fp == area[i]
        assert min(tp, fp, fn) >= 0 and tp + fp + fn <= 65536
        counts[a["patient"]] += [tp, fp, fn]
    values = []
    for row in read(folder / "patients.csv"):
        a, b, c = counts.pop(row["patient"])
        assert (a, b, c) == tuple(int(row[k]) for k in ("tp", "fp", "fn"))
        if a + c:
            values.append((2 * a / (2 * a + b + c), a / (a + b + c)))
    assert not counts
    assert len(values) == score["n"]
    assert np.allclose(np.mean(values, axis=0), [score["dice"], score["iou"]], atol=1e-10)


def verify_round2(app, original, rows, sample):
    root = RESULT / "round2"
    release = load(root / "release.json")
    model = Predictor.published(round2=True)
    assert model.cfg["base"] == original.sha
    assert model.cfg["manifest"] == original.cfg["manifest"]
    assert digest(root / "selection.json") == release["validation"]
    selected = load(root / "selection.json")["selected"]
    assert selected["threshold"] == model.cfg["threshold"]
    assert selected["area"] == model.area == model.cfg["area"]
    assert selected["fpr"] <= model.cfg["max_empty_fpr"]
    history = read(RUN / "R2/refine/epochs.csv")
    completed = load(RUN / "R2/refine/completed.json")
    assert release["epoch"] == completed["chosen"] <= len(history) == completed["epochs"]
    initial = load(RUN / "R2/F0/completed.json")
    assert initial["best"] == model.cfg["parent"]
    assert initial["chosen"] == model.cfg["parent_epoch"]
    assert app.get("/api/status").json()["round2"] == model.sha[:12]
    answer = app.post("/api/predict?model=R2", content=sample).json()
    assert answer["model"] == "R2"
    assert base64.b64decode(answer["mask"].split(",")[1]) == model.single(sample)[1]["mask"]
    summary = load(root / "comparison.json")
    assert app.get("/api/round2").json() == summary
    # Recompute patient averages and confirm the masks belong to the same folds.
    parts = {"test": {"-1"}, "validation": {"0"}, "train": {"1", "2", "3", "4"}}
    expected = {(k, key) for k in parts for key in ["D0", "R2"]} | {("test", "R2_gray")}
    for line in summary["scores"]:
        split, key = line["split"], line["model"]
        expected.remove((split, key))
        part = [r for r in rows if r["fold"] in parts[split]]
        folder = root / split / key
        score = load(folder / "metrics.json")
        verify_table(folder, part, score)
        assert score["dice"] == line["dice"] and score["recall"] == line["recall"]
        assert score["empty"] - score["correct_empty"] == line["false_positives"]
    assert not expected
    print(f"Verified R2 epoch {release['epoch']}, seven matched evaluations and live prediction.")


def verify():
    summary = load(RESULT / "summary.json")
    dev = summary["development"]
    audit = load(SPLIT / "audit.json")
    patients = read(SPLIT / "patients.csv")
    group = {r["patient"]: r["fold"] for r in patients}
    rows = read(SPLIT / "manifest.csv")
    assert len(group) == len(patients)
    assert digest_csv(SPLIT / "manifest.csv") == audit["manifest"]
    assert digest_csv(SPLIT / "patients.csv") == audit["patients"]
    assert all(group[r["patient"]] == r["fold"] for r in rows)
    assert all(int(r["id"]) == i for i, r in enumerate(rows))
    assert [len([i for i in patients if i["fold"] == str(f)]) for f in range(-1, 5)] == [
        16,
        19,
        19,
        19,
        19,
        18,
    ]
    # Frozen metadata ties the validation run to the independent results.
    release = load(RESULT / "release.json")
    assert release["validation"] == digest(RESULT / "validation/selection.json")
    assert load(RESULT / "test/scores.json")["release"] == digest(RESULT / "release.json")
    assert release["selected"] == max(
        MAIN, key=lambda k: (dev["scores"][k]["dice"], -dev["params"][k])
    )
    assert release["area"] == max(dev["areas"], key=lambda r: (r["dice"], -r["area"]))["area"]
    assert dev == load(RESULT / "validation/selection.json")
    assert summary["test"] == load(RESULT / "test/scores.json")["scores"]
    for key in JOBS:
        assert digest(WEIGHT / (key + ".pt")) == dev["weights"][key]
        if key in MAIN:
            assert dev["weights"][key] == release["weights"][key]
        root = RUN / key[0] / ("F" + key[1])
        cfg = load(root / "config.json")
        assert cfg["manifest"] == audit["manifest"]
        logs = read(root / "epochs.csv")
        assert len(logs) == cfg["epochs"]
        assert all(
            int(s["epoch"]) == i and all(math.isfinite(float(v)) for v in s.values())
            for i, s in enumerate(logs, 1)
        )
        verify_table(
            RESULT / "validation" / key,
            [r for r in rows if r["fold"] == key[1]],
            dev["scores"][key],
        )
    oof = read(RESULT / "validation/oof.csv")
    assert len(oof) == len(set(r["patient"] for r in oof))
    assert {r["patient"]: r["fold"] for r in oof} == {p: f for p, f in group.items() if f != "-1"}
    assert len(CV) == 5
    for key in MAIN + ["published"]:
        verify_table(
            RESULT / "test" / key, [r for r in rows if r["fold"] == "-1"], summary["test"][key]
        )
    # The packaged app must run entirely from public samples and published weights.
    app = TestClient(app_factory())
    model = Predictor.published()
    assert app.get("/api/status").json()["version"] == summary["version"]
    for case in summary["cases"]:
        folder = RESULT / "cases"
        i = case["id"]
        assert rows[i]["fold"] == "-1"
        original = (folder / f"{i}-input.png").read_bytes()
        expected = (folder / f"{i}-result.png").read_bytes()
        answer = app.post("/api/predict", content=original)
        assert answer.status_code == 200
        assert base64.b64decode(answer.json()["mask"].split(",")[1]) == expected
        assert model.single(original)[1]["mask"] == expected
        pred = cv2.imdecode(np.frombuffer(expected, np.uint8), 0) > 0
        gt = cv2.imread(str(folder / f"{i}-y.png"), 0) > 0
        assert int((pred & gt).sum()) == case["tp"]
        assert int((pred & ~gt).sum()) == case["fp"]
        assert int((~pred & gt).sum()) == case["fn"]
    if (RESULT / "round2/release.json").is_file():
        sample = RESULT / "cases" / f"{summary['cases'][0]['id']}-input.png"
        verify_round2(app, model, rows, sample.read_bytes())
    print(
        f"Verified {len(rows)} slices, {len(patients)} patients, {len(JOBS)} runs, "
        f"{len(oof)} out-of-fold predictions, {len(summary['cases'])} CLI/API case pairs."
    )


if __name__ == "__main__":
    verify()
