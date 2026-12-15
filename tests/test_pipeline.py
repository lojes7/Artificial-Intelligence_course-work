"""Small CPU checks. All byte inputs are synthetic and contain no clinical data."""

import base64
import io

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from src import api, inference
from src.common import config, digest, save
from src.data import assign, frame, normalize, restore
from src.inference import Predictor, cleanup, decode, entropy, png
from src.metrics import scores, summarize
from src.model import UNet, loss
from src.study import curves
from src.train import augment

torch.set_num_threads(2)


def test_split_reproducible_and_grouped():
    # The same ID may have many slices but can appear in only one fold.
    stats = {str(i): (i % 10 + 1, 30) for i in range(110)}
    f = assign(stats, 2026, 0.15)
    assert f == assign(dict(reversed(list(stats.items()))), 2026, 0.15)
    assert f != assign(stats, 2027, 0.15)
    assert set(f) == set(stats)
    assert sorted(list(f.values()).count(k) for k in range(5)) == [18, 19, 19, 19, 19]
    assert list(f.values()).count(-1) == 16


def test_geometry():
    x = np.zeros((51, 117), np.float32)
    x[10:25, 40:53] = 1
    y, t = frame(x, 96)
    assert y.shape == (96, 96)
    xx = restore(y, t)
    assert xx.shape == x.shape
    assert np.abs(np.array(np.where(xx > 0.5)).mean(1) - [17, 46]).max() < 1


def test_shared_augmentation():
    x = np.zeros((96, 96), np.float32)
    x[10:40, 23:51] = 1
    for seed in range(4):
        im, m = augment(x, x.astype("uint8"), np.random.default_rng(seed), config())
        assert set(np.unique(m)) == {0, 1}
        assert np.mean((im > 0.5) != m) < 0.002


@pytest.mark.parametrize("attention", [True, False])
def test_shapes_backward_empty(attention):
    net = UNet(4, attention)
    x = torch.randn(2, 1, 64, 64)
    z = net(x)
    assert z.shape == x.shape
    objective = loss(z, torch.zeros_like(z), 0.5)
    objective.backward()
    assert torch.isfinite(objective) and torch.isfinite(net.out.weight.grad).all()


def test_empty_and_foreground_rules():
    assert scores(3, 0, 0)["dice"] == 1
    assert scores(0, 1, 1)["dice"] == 0
    assert scores(0, 1, 0)["iou"] == 0
    assert scores(0, 0, 1)["precision"] is None
    assert scores(0, 0, 0)["dice"] is None
    assert scores(2, 2, 0)["iou"] == 0.5


def test_pool_before_average():
    rows = [dict(patient=p, id=i, slice=i) for i, p in enumerate("aabc")]
    target = np.array([[1, 1], [0, 0], [1, 0], [0, 0]], dtype=bool)
    pred = np.array([[1, 1], [1, 1], [0, 0], [0, 0]], dtype=bool)
    s, p, sl = summarize(rows, pred, target)
    assert p[0]["dice"] == pytest.approx(2 / 3)
    assert s["dice"] == pytest.approx(1 / 3)
    assert s["empty_patients"] == 1 and s["fpr_empty"] == 0.5
    assert sl[-1]["dice"] is None


def test_cleanup_and_entropy():
    m = np.zeros((256, 256), bool)
    m[0, 0] = 1
    m[50:53, 50:53] = 1
    assert cleanup(m, 8).sum() == 9 and cleanup(m, 0).sum() == 10
    assert cleanup(m, 10).sum() == 0
    assert np.allclose(entropy(np.array([0, 0.5, 1], np.float32)), [0, 1, 0], atol=1e-5)


def test_curves():
    t = np.array([[[0, 1], [0, 1]]])
    assert curves(t.astype(float), t)["auc"] == 1
    assert curves(np.full_like(t, 0.5, dtype=float), t)["ap"] == 0.5
    assert curves(1 - t, t)["auc"] == 0


def scan():
    return np.arange(64 * 96, dtype=np.uint8).reshape(64, 96)


def test_channels():
    x = scan()
    f = io.BytesIO()
    Image.fromarray(np.stack([x * 0, x, x // 3], axis=-1)).save(f, format="TIFF")
    assert np.array_equal(decode(f.getvalue(), "kaggle"), x)
    assert np.array_equal(normalize(decode(png(x))), normalize(decode(f.getvalue())))
    assert np.isfinite(normalize(x * 0)).all()
    with pytest.raises(ValueError):
        decode(f.getvalue(), "flair")


def test_multi_page():
    f = io.BytesIO()
    im = Image.fromarray(scan())
    im.save(f, format="TIFF", save_all=True, append_images=[im])
    with pytest.raises(ValueError):
        decode(f.getvalue())


@pytest.mark.parametrize(
    "data", [b"", b"bad", png(scan() * 0), png(np.zeros((32, 32, 3), np.uint8)), png(scan()[:12])]
)
def test_invalid(data):
    with pytest.raises(ValueError):
        decode(data)


def test_http_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(inference, "RESULT", tmp_path)
    client = TestClient(api.app_factory())
    assert not client.get("/api/status").json()["ready"]
    assert client.post("/api/predict", content=png(scan())).status_code == 503


def test_http_parity(tmp_path, monkeypatch):
    # Use an isolated, randomly initialized network for interface checks only.
    c = dict(size=64, width=4, attention=False, threshold=0.5)
    path = tmp_path / "C0.pt"
    torch.save(dict(config=c, model=UNet(4).state_dict()), path)
    save(
        tmp_path / "release.json",
        dict(selected="C0", weights={"C0": digest(path)}, config=c, area=0),
    )
    monkeypatch.setattr(inference, "RESULT", tmp_path)
    monkeypatch.setattr(inference, "WEIGHT", tmp_path)
    client = TestClient(api.app_factory())
    buf = png(scan())
    resp = client.post("/api/predict", content=buf).json()
    assert (resp["width"], resp["height"]) == (96, 64)
    raw = base64.b64decode(resp["mask"].split(",")[1])
    assert raw == Predictor.published().single(buf)[1]["mask"]
    assert "dice" not in resp
    assert client.post("/api/predict", content=b"").status_code == 422
    assert client.post("/api/preview", content=buf).json()["original"] == resp["original"]
    assert client.post("/api/predict", content=b"a" * (8 * 1024 * 1024 + 1)).status_code == 413
    assert client.post("/api/predict?kind=bad", content=buf).status_code == 422
    assert client.post("/api/predict?opacity=2", content=buf).status_code == 422
    multi = io.BytesIO()
    frame = Image.fromarray(scan())
    frame.save(multi, format="TIFF", save_all=True, append_images=[frame])
    assert client.post("/api/predict", content=multi.getvalue()).status_code == 422
    flat = png(np.full((64, 96), 7, np.uint8))
    assert client.post("/api/predict", content=flat).status_code == 422
    path.write_bytes(b"corrupt")
    assert not TestClient(api.app_factory()).get("/api/status").json()["ready"]
