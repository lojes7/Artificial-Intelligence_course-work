"""Plot original FLAIR and matched masks from a frozen comparison, without re-scoring."""

import os
from functools import cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .common import read
from .data import dataset
from .inference import gray
from .round2 import OUT

INK = "#11243A"
MUTED = "#465F77"
AMBER = (255, 187, 74)
CYAN = (25, 222, 221)


@cache
def font(size, bold=False):
    # Allow an explicit CJK font on systems without the standard macOS fonts.
    for path in [
        os.environ.get("FLAIR_FONT"),
        "/System/Library/Fonts/STHeiti " + ("Medium" if bold else "Light") + ".ttc",
        "C:/Windows/Fonts/msyh.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ]:
        if path and Path(path).is_file():
            return ImageFont.truetype(path, size)
    raise FileNotFoundError("Use FLAIR_FONT to specify a CJK TrueType font")


def roi(truth):
    # Zoom is chosen only from the annotation. Never center on either model.
    yy, xx = np.nonzero(truth)
    size = min(256, max(64, int(1.8 * (1 + max(np.ptp(xx), np.ptp(yy))))))
    x = int(np.clip((xx.min() + xx.max() - size) // 2, 0, 256 - size))
    y = int(np.clip((yy.min() + yy.max() - size) // 2, 0, 256 - size))
    return x, y, size


def panel(bg, gt, prediction, box, side):
    # Bilinear interpolation for display only. Binary masks remain nearest-neighbour.
    x, y, w = box

    def scale(a, kind):
        return cv2.resize(a[y : y + w, x : x + w], (side, side), interpolation=kind)

    canvas = np.repeat(scale(bg, cv2.INTER_LINEAR)[..., None], 3, axis=-1)
    ref = scale(gt.astype(np.uint8), cv2.INTER_NEAREST)
    if prediction is not None:
        sel = scale(prediction.astype(np.uint8), cv2.INTER_NEAREST) > 0
        canvas[sel] = 0.39 * canvas[sel] + 0.61 * np.array(CYAN)
    else:
        canvas[ref > 0] = 0.58 * canvas[ref > 0] + 0.42 * np.array(AMBER)
    contour, _ = cv2.findContours(ref, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas, contour, -1, AMBER, 2, cv2.LINE_AA)
    return Image.fromarray(canvas)


def plot(path, title, subset, flair, target, old, new):
    side = 288
    step = side + 16
    lane = side + 92
    left = 38
    width = left * 2 + step * 4 - 16
    height = 176 + lane * len(subset) + 58
    img = Image.new("RGB", (width, height), "#F3F6FA")
    draw = ImageDraw.Draw(img)

    def label(x, y, s, sz=21, color=INK, bold=False):
        draw.text((x, y), s, fill=color, font=font(sz, bold), anchor="lt")

    label(left, 28, title, 34, INK, True)
    label(
        left,
        82,
        "橙色轮廓为人工标注，青色为模型预测。后三列放大同一区域，Dice 按整张切片计算。",
        21,
        MUTED,
    )
    for i, s in enumerate(["FLAIR 原图", "人工标注", "D0 原模型", "R2 第二轮"]):
        label(left + i * step, 130, s, 24, INK, True)
    for row, (i, r) in enumerate(subset):
        y = 176 + row * lane
        idx = int(r["id"])
        bg = gray(flair[idx])
        gt = target[idx] > 0
        box = roi(gt)
        a, b, w = box
        full = (
            Image.fromarray(bg)
            .resize((side, side), Image.Resampling.BILINEAR)
            .convert("RGB")
        )
        ImageDraw.Draw(full).rectangle(
            tuple(round(t * side / 256) for t in (a, b, a + w, b + w)),
            outline=AMBER,
            width=2,
        )
        img.paste(full, (left, y))
        for j, pred in enumerate([None, old[i], new[i]], 1):
            img.paste(panel(bg, gt, pred, box, side), (left + j * step, y))
        label(left, y + side + 13, r["patient"] + "  /  " + r["slice"], 19, INK, True)
        label(left + step, y + side + 13, r["area"] + " 像素", 20, MUTED)
        for j, key in enumerate(["D0", "R2"], 2):
            score = float(r[key + "_dice"])
            text = f"Dice  {score:.3f}" + ("  ·  完全漏分" if not score else "")
            label(
                left + j * step,
                y + side + 13,
                text,
                20,
                "#A33C26" if score == 0 else INK,
                True,
            )
        if row < len(subset) - 1:
            draw.line(
                (left, y + side + 58, width - left, y + side + 58),
                fill="#CDD9E5",
                width=2,
            )
    label(
        left,
        height - 56,
        "FLAIR Lab    /    同一测试集 · 原始三通道 TIFF    /    仅供课程实验",
        18,
        MUTED,
    )
    img.save(path)


def select_examples(rows):
    # Include a recovery, the previously discussed patient and a regression.
    positive = [(i, r) for i, r in enumerate(rows) if int(r["area"]) > 0]
    tiny = [item for item in positive if int(item[1]["area"]) <= 256]
    selected = []

    def pick(items, reverse=True):
        candidates = [item for item in items if item not in selected]
        if candidates:
            selected.append(
                sorted(
                    candidates,
                    key=lambda item: float(item[1]["delta"]),
                    reverse=reverse,
                )[0]
            )

    pick([e for e in tiny if int(e[1]["D0_tp"]) == 0] or tiny)
    pick(
        [
            e
            for e in positive
            if e[1]["patient"] == "TCGA_HT_7680" and e[1]["slice"] == "6"
        ]
    )
    pick([e for e in positive if int(e[1]["area"]) <= 1000], False)
    return selected, tiny


def gallery():
    rows = read(OUT / "test/paired_slices.csv")
    _, flair, target = dataset()

    def get(key):
        with np.load(OUT / "test" / key / "masks.npz") as records:
            if [int(r["id"]) for r in rows] != records["ids"].tolist():
                raise ValueError("Mask IDs do not match the comparison")
            return np.unpackbits(records["masks"], axis=-1)

    old, new = get("D0"), get("R2")
    selected, tiny = select_examples(rows)
    plot(
        OUT / "examples.png",
        "两轮模型分割对照   /   典型切片",
        selected,
        flair,
        target,
        old,
        new,
    )
    plot(
        OUT / "tiny.png",
        f"极小区域全部 {len(tiny)} 张切片   /   标注面积 1 至 256 像素",
        tiny,
        flair,
        target,
        old,
        new,
    )
    print("Shown cases:", [r["image"] for _, r in selected])


if __name__ == "__main__":
    gallery()
