"""Exercise the full nine-run protocol against temporary geometric test patterns."""

import cv2
import numpy as np
import pytest

from src import common, data, export, inference, study, train


def test_rehearsal(tmp_path, monkeypatch):
    # Isolate every output and use rectangles, never patient images or production models.
    for module in (common, data, export, inference, study, train):
        for name in ("SPLIT", "RUN", "RESULT", "WEIGHT", "RAW", "CACHE"):
            if hasattr(module, name):
                monkeypatch.setattr(module, name, tmp_path / name)
                (tmp_path / name).mkdir(exist_ok=True)
    cfg = common.config()
    cfg.update(size=32, width=4, batch=8, epochs=1, noise=[0.02], shift=[-2, 2])
    cfg["groups"]["E"]["width"] = 2
    scans = []
    masks = []
    rows = []
    patients = []
    for fold in range(-1, 5):
        for j in range(2):
            for frame in (0, 1):
                i = len(rows)
                x = np.zeros((256, 256), np.uint8)
                x[50:180, 55:170] = 65
                y = np.zeros_like(x)
                if frame:
                    x[70 + i : 100 + i, 100:130] = 152
                    y[70 + i : 100 + i, 100:130] = 1
                name = f"example-{i}.tif"
                cv2.imwrite(str(data.RAW / name), np.stack([x] * 3, axis=2))
                scans.append(data.normalize(x))
                masks.append(y)
                patient = f"fixture-{fold}-{j}"
                rows.append(
                    dict(
                        id=i, patient=patient, fold=fold, slice=frame, area=int(y.sum()), image=name
                    )
                )
            patients.append(dict(patient=patient, fold=fold))
    common.table(data.SPLIT / "manifest.csv", rows)
    common.table(data.SPLIT / "patients.csv", patients)
    common.save(
        data.SPLIT / "audit.json",
        dict(
            seed=cfg["seed"],
            splits={},
            manifest=common.digest(data.SPLIT / "manifest.csv"),
            patients=common.digest(data.SPLIT / "patients.csv"),
        ),
    )
    np.save(data.CACHE / "flair.npy", np.array(scans))
    np.save(data.CACHE / "mask.npy", np.array(masks))
    # A missing freeze must stop evaluation before reading a single test image.
    with pytest.raises(FileNotFoundError):
        study.evaluate(cfg)
    train.train(cfg)
    study.validate(cfg)
    study.freeze(cfg)
    before = common.digest(study.RESULT / "release.json")
    train.train(cfg)
    study.validate(cfg)
    assert common.digest(study.RESULT / "release.json") == before
    study.evaluate(cfg)
    export.export()
    summary = common.load(study.RESULT / "summary.json")
    assert len(summary["runs"]) == 9
    assert summary["test"]["published"]["n"] == 2
    assert summary["development"]["cv"]["n"] == 10
    assert all(s["patient"].startswith("fixture--1-") for s in summary["cases"])
    assert set(summary["test"]) == set(study.MAIN + ["published"])
