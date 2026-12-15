"""Check split boundaries, multi-channel handling, and paired score semantics."""

import base64
import io
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from src import api, inference
from src.common import ROOT, config, digest, save
from src.compare import bands, calibrate, paired, statistics
from src.data import frame, restore, rgb_normalize
from src.inference import Predictor, decode
from src.metrics import summarize
from src.model import UNet
from src.round2 import augment, development, objective, sampler, warm_start

C = config(ROOT / "configs/round2.yaml")
torch.set_num_threads(2)


def test_patient_guard_and_area_sampling():
    rows = [
        {"fold": f, "patient": str(i), "area": a}
        for i, (f, a) in enumerate(
            [
                (1, 0),
                (1, 0),
                (2, 1),
                (2, 256),
                (3, 257),
                (4, 1000),
                (4, 1001),
                (0, 150),
                (-1, 50),
            ]
        )
    ]
    train, val = development(rows)
    assert len(train) == 7 and len(val) == 1
    p = sampler(train, C)
    assert np.allclose([p[:2].sum(), p[2:4].sum(), p[4:6].sum(), p[6]], C["sampling"])
    with pytest.raises(ValueError):
        development([*rows, {"fold": -1, "patient": "0"}])
    # No test data may enter the calibration grid, even alongside validation rows.
    with pytest.raises(ValueError):
        calibrate(rows, None, None, C)


def test_original_flair_warm_start():
    # At initialization the additional channels have exactly zero influence.
    torch.manual_seed(123)
    base = SimpleNamespace(net=UNet(4, True).eval())
    model = warm_start(base, dict(C, width=4, attention=True)).eval()
    x = torch.randn(2, 3, 64, 64)
    assert torch.allclose(model(x), base.net(x[:, 1:2]), atol=1e-6)
    assert base.net.down[0][0].weight.size(1) == 1
    for positive in (False, True):
        z = model(x)
        target = torch.zeros_like(z)
        if positive:
            target[0, 0, 20:23, 12:14] = 1
        loss = objective(z, target, C)
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(model.out.weight.grad).all()


def test_rgb_geometry_and_augmentation():
    a = np.zeros((64, 96, 3), np.float32)
    a[21:41, 35:55] = 1
    b, transform = frame(a, 96)
    assert b.shape == (96, 96, 3)
    assert np.array_equal(restore(b[..., 1], transform), a[..., 1])
    y = np.uint8(b[..., 1])
    original = b.copy()
    x, m = augment(b, y, np.random.default_rng(44), C)
    assert np.mean((x[..., 1] > 0.5) != m) < 0.005
    assert np.array_equal(b, original)
    assert set(np.unique(m)) == {0, 1}


def test_area_stats_and_pairing():
    part = [
        {"id": i, "patient": str(i), "slice": i, "fold": 0, "image": f"{i}.tif"}
        for i in range(4)
    ]
    y = np.zeros((4, 64, 64), bool)
    y[0, :16, :16] = True
    y[1, :16, :17] = True
    y[2, :33, :33] = True
    old = y.copy()
    old[0] = False
    new = y.copy()
    new[1] = False
    _, a, sl = summarize(part, old, y)
    _, b, sr = summarize(part, new, y)
    assert bands(sl)["tiny"]["miss"] == 1 and bands(sr)["tiny"]["miss"] == 0
    assert bands(sr)["small"]["n"] == 2
    pairs = paired(sl, sr, part)
    assert pairs[-1]["delta"] is None
    delta = statistics(paired(a, b), pairs)
    assert delta["tiny"] == {"recovered": 1, "lost": 0}
    assert delta["positive"] == {"recovered": 1, "lost": 1}
    assert delta["delta"] == 0
    # Include a weak false positive on the empty image that calibration must reject.
    p = y.astype(float)
    p[-1] = 0.30
    _, best = calibrate(part, p, y, dict(C, thresholds=[0.2, 0.5], areas=[0]))
    assert best["threshold"] == 0.5 and best["fpr"] == 0


def test_http_model_choice(tmp_path, monkeypatch):
    monkeypatch.setattr(inference, "RESULT", tmp_path)
    monkeypatch.setattr(inference, "WEIGHT", tmp_path)
    for key, channels in [("D0", 1), ("R2", 3)]:
        cfg = {
            "size": 64,
            "width": 4,
            "channels": channels,
            "attention": True,
            "threshold": 0.5,
            "area": 0,
        }
        path = tmp_path / (key + ".pt")
        torch.save({"config": cfg, "model": UNet(4, True, channels).state_dict()}, path)
        folder = tmp_path if channels == 1 else tmp_path / "round2"
        save(
            folder / "release.json",
            {"selected": key, "weights": {key: digest(path)}, "area": 0, "config": cfg},
        )
    arr = np.random.default_rng(12).integers(0, 256, (80, 64, 3), dtype=np.uint8)
    f = io.BytesIO()
    Image.fromarray(arr).save(f, format="TIFF")
    body = f.getvalue()
    assert np.array_equal(decode(body), arr[..., 1])
    assert np.array_equal(decode(body, channels=3), arr)
    client = TestClient(api.app_factory())
    assert client.post("/api/predict", content=body).json()["model"] == "D0"
    assert client.post("/api/predict?model=unknown", content=body).status_code == 422
    obj = client.post("/api/predict?model=R2", content=body).json()
    assert obj["model"] == "R2" and obj["input_channels"] == 3
    model = Predictor.published(round2=True)
    out = base64.b64decode(obj["mask"].split(",")[1])
    expected = model.mask(model.predict([rgb_normalize(arr)], normalized=True)[0])
    assert np.array_equal(np.asarray(Image.open(io.BytesIO(out))) > 0, expected)
    grayscale = inference.png(arr[..., 1])
    assert (
        client.post("/api/predict?model=R2", content=grayscale).json()["input_channels"]
        == 1
    )
    # Broken R2 must not break or silently replace the baseline.
    (tmp_path / "R2.pt").write_bytes(b"broken")
    client = TestClient(api.app_factory())
    assert client.post("/api/predict?model=R2", content=body).status_code == 503
    assert client.post("/api/predict", content=body).status_code == 200


def test_negative_penalty_and_degenerate_selection():
    # The second phase must penalize an empty-slice false alarm without
    # changing the positive-slice objective at the same loss coefficients.
    z = torch.zeros((1, 1, 32, 32), requires_grad=True)
    c = dict(C, negative_penalty=12.0)
    for value in [0, 1]:
        y = torch.full_like(z, value)
        extra = objective(z, y, c) - objective(z, y, C)
        assert extra.item() == pytest.approx(0 if value else 3.0)
    rows = [{"fold": 0, "id": i, "patient": str(i), "slice": i} for i in range(2)]
    empty = np.zeros((2, 32, 32), bool)
    truth = empty.copy()
    truth[0, 1, 1] = True
    with pytest.raises(ValueError):
        calibrate(rows, empty, truth, dict(C, thresholds=[0.5], areas=[0]))
