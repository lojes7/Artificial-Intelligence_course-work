"""One checkpoint format and probability path for batch, CLI and HTTP."""

import io
import time

import cv2
import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

from .common import RESULT, WEIGHT, digest, load
from .data import frame, normalize, restore, rgb_normalize
from .model import UNet

LIMIT = 8 * 1024 * 1024


def decode(data, kind="auto", *, channels=1):
    if not data or len(data) > LIMIT:
        raise ValueError("请选择不超过 8 MB 的非空文件")
    try:
        with Image.open(io.BytesIO(data), formats=["PNG", "TIFF"]) as im:
            if min(im.size) < 32 or max(im.size) > 2048 or im.n_frames != 1:
                raise ValueError("仅接受单帧图像，边长需为 32 至 2048 像素")
            if kind not in ("auto", "flair", "kaggle"):
                raise ValueError("未知的输入类型")
            if im.mode == "RGB" and im.format == "TIFF" and kind != "flair":
                x = np.asarray(im)
                if channels == 1:
                    x = x[:, :, 1]
            elif im.mode in ("L", "I;16", "I;16B") and kind != "kaggle":
                x = np.asarray(im)
            else:
                raise ValueError("请选择灰度 PNG、灰度 TIFF 或数据集三通道 TIFF")
    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        OSError,
        SyntaxError,
        EOFError,
        OverflowError,
    ) as e:
        raise ValueError("文件无法读取，请检查格式及文件完整性") from e
    flair = x[..., 1] if x.ndim == 3 else x
    if flair.min() == flair.max():
        raise ValueError("图像强度没有变化，请换一张有效的 FLAIR 切片")
    return x


def cleanup(mask, area):
    # Threshold is specified on a 256 by 256 reference grid.
    if not area or not mask.any():
        return mask
    _, index, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= area * mask.size / (256**2)
    keep[0] = False
    return keep[index]


def entropy(prob):
    p = prob.clip(1e-7, 1 - 1e-7)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def gray(x):
    return np.uint8(np.clip(x * 255, 0, 255).round())


def paint(x, mask, opacity=0.48, color=(34, 197, 235)):
    # Return RGB for both Pillow exports and browser image comparisons.
    base = np.repeat(gray(x)[:, :, None], 3, axis=2)
    base[mask] = np.uint8((1 - opacity) * base[mask] + opacity * np.array(color))
    return base


def png(data):
    f = io.BytesIO()
    Image.fromarray(data).save(f, format="PNG")
    return f.getvalue()


class Predictor:
    def __init__(self, path, area=0):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        c = self.cfg = checkpoint["config"]
        self.channels = c.get("channels", 1)
        self.net = UNet(c["width"], c["attention"], self.channels)
        self.net.load_state_dict(checkpoint["model"])
        self.net.eval().to(memory_format=torch.channels_last)
        self.area = area
        self.key = path.stem
        self.sha = digest(path)

    @classmethod
    def published(cls, *, round2=False):
        # Keep original callers pinned to the first release even after fine-tuning.
        folder = RESULT / "round2" if round2 else RESULT
        r = load(folder / "release.json")
        if round2 and (r["selected"] != "R2" or r["config"]["channels"] != 3):
            raise ValueError("第二轮发布信息不匹配")
        key = r["selected"]
        path = WEIGHT / (key + ".pt")
        if digest(path) != r["weights"][key]:
            raise ValueError("权重校验失败")
        model = cls(path, r["area"])
        if model.cfg != r["config"]:
            raise ValueError("发布参数不匹配")
        return model

    @torch.inference_mode()
    def forward(self, batch):
        inputs = torch.from_numpy(batch)
        inputs = inputs.permute(0, 3, 1, 2) if self.channels == 3 else inputs[:, None]
        z = self.net(inputs.to(next(self.net.parameters()).device))
        return z.sigmoid().cpu().numpy()[:, 0]

    def predict(self, images, normalized=False):
        # Keep the same scale, padding and probability interpolation in all modes.
        transform = rgb_normalize if self.channels == 3 else normalize
        records = [frame(x if normalized else transform(x), self.cfg["size"]) for x in images]
        probs = self.forward(np.stack([p[0] for p in records]))
        return [restore(p, t) for p, (_, t) in zip(probs, records)]

    def mask(self, prob):
        return cleanup(prob >= self.cfg["threshold"], self.area)

    def single(self, data, kind="auto", opacity=0.48):
        start = time.perf_counter()
        raw = decode(data, kind, channels=self.channels)
        inputs = rgb_normalize(raw) if self.channels == 3 else normalize(raw)
        # Both overlays use FLAIR as the reference plane, including full TIFF uploads.
        x = inputs[..., 1] if inputs.ndim == 3 else inputs
        prob = self.predict([inputs], normalized=True)[0]
        mask = self.mask(prob)
        images = dict(
            original=png(gray(x)),
            mask=png(mask.astype("uint8") * 255),
            overlay=png(paint(x, mask, opacity)),
        )
        meta = dict(
            model=self.key,
            input_channels=3 if raw.ndim == 3 else 1,
            version=self.sha[:12],
            width=x.shape[1],
            height=x.shape[0],
            pixels=int(mask.sum()),
            elapsed_ms=round((time.perf_counter() - start) * 1000, 2),
        )
        return meta, images
