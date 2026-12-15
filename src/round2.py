"""Fine-tune a copy of D0. All model selection uses fold zero exclusively."""

import argparse
import math
import platform
import time
from copy import deepcopy

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .common import RESULT, ROOT, RUN, SPLIT, WEIGHT, config, digest, load, save, table
from .data import RAW, dataset, rgb_normalize
from .inference import Predictor, cleanup
from .metrics import summarize
from .model import UNet
from .train import save_pt

INITIAL = RUN / "R2" / "F0"
WORK = RUN / "R2" / "refine"
OUT = RESULT / "round2"
MODEL = WEIGHT / "R2.pt"


def read_image(row):
    # OpenCV returns BGR. Use RGB consistently with uploaded files.
    raw = cv2.imread(str(RAW / row["image"]), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.shape != (256, 256, 3):
        raise ValueError(row["image"])
    return rgb_normalize(raw[..., ::-1])


def tensors(rows, masks, size):
    # Only explicitly selected development rows are decoded here.
    x = np.empty((len(rows), size, size, 3), np.float32)
    y = np.empty((len(rows), size, size), np.uint8)
    for i, r in enumerate(rows):
        x[i] = cv2.resize(read_image(r), (size, size))
        y[i] = cv2.resize(
            masks[r["id"]], (size, size), interpolation=cv2.INTER_NEAREST_EXACT
        )
    return x, y


def augment(x, y, rng, c):
    # Shared spatial map, nearest-neighbour labels, image-only intensity changes.
    n = len(y)
    mat = cv2.getRotationMatrix2D(
        ((n - 1) / 2, (n - 1) / 2),
        rng.uniform(-c["rotation"], c["rotation"]),
        rng.uniform(*c["scale"]),
    )
    if rng.random() < c["flip"]:
        mat[0] *= -1
        mat[0, 2] += n - 1
    mat[:, 2] += n * rng.uniform(-c["shift"], c["shift"], 2)
    x = cv2.warpAffine(x, mat, (n, n))
    y = cv2.warpAffine(y, mat, (n, n), flags=cv2.INTER_NEAREST)
    x **= np.float32(rng.uniform(1 - c["gamma"], 1 + c["gamma"]))
    x *= rng.uniform(1 - c["gain"], 1 + c["gain"], 3).astype(np.float32)
    if rng.random() < 0.45:
        x += (
            (x > 0)
            * rng.standard_normal(x.shape, dtype=np.float32)
            * np.float32(rng.uniform(0, c["noise"]))
        )
    if rng.random() < c["flair_only"]:
        x[..., 0] = x[..., 2] = x[..., 1]
    return x.clip(0, 1), y


def sampler(rows, c):
    # In each area band, dampen the contribution of patients with many slices.
    groups = np.searchsorted([0, 256, 1000], [r["area"] for r in rows])
    p = np.zeros(len(rows))
    for b, freq in enumerate(c["sampling"]):
        idx = np.flatnonzero(groups == b)
        if not len(idx):
            continue
        _, inverse, counts = np.unique(
            [rows[i]["patient"] for i in idx], return_inverse=True, return_counts=True
        )
        w = counts[inverse] ** -0.5
        p[idx] = freq * w / w.sum()
    return p / p.sum()


def objective(z, target, c):
    # Pixel BCE suppresses background. Per-positive-slice Dice gives small masks
    # a voice alongside batch Tversky, which penalizes omitted foreground more.
    p = z.sigmoid()
    target = target.float()
    tp = (p * target).sum((1, 2, 3))
    volume = target.sum((1, 2, 3))
    predicted = p.sum((1, 2, 3))
    a = c["fn_weight"]
    tv = (tp.sum() + 1) / (a * volume.sum() + (1 - a) * predicted.sum() + 1)
    pos = (volume > 0).float()
    dice_loss = (
        (1 - (2 * tp + 1) / (predicted + volume + 1)) * pos
    ).sum() / pos.sum().clamp_min(1)
    b, t, d = c["loss_weights"]
    # Penalize confident spurious foreground on empty slices without dropping
    # the small positives. Average per image to avoid a batch-size dependency.
    penalty = 0.0
    if c.get("negative_penalty"):
        penalty = (
            c["negative_penalty"] * ((1 - pos) * p.square().mean((1, 2, 3))).mean()
        )
    return (
        penalty
        + b * F.binary_cross_entropy_with_logits(z, target)
        + t * (1 - tv)
        + d * dice_loss
    )


def score_masks(rows, pred, truth, c):
    # Rank by patient Dice, two small-area slice metrics, and patient recall.
    overall, _, slices = summarize(rows, pred, truth)
    small = [s for s in slices if 0 < s["tp"] + s["fn"] <= 1000]
    tiny = [s for s in small if s["tp"] + s["fn"] <= 256]
    sd = float(np.mean([s["dice"] for s in small])) if small else 0.0
    hit = float(np.mean([s["tp"] > 0 for s in tiny])) if tiny else 0.0
    fpr = overall["fpr_empty"] or 0.0
    score = np.dot(
        c["selection_weights"], [overall["dice"], sd, hit, overall["recall"]]
    )
    score -= fpr + 2 * max(0, fpr - c["max_empty_fpr"])
    return {
        "dice": overall["dice"],
        "recall": overall["recall"],
        "small_dice": sd,
        "tiny_hits": sum(s["tp"] > 0 for s in tiny),
        "tiny_n": len(tiny),
        "fpr": fpr,
        "score": float(score),
    }


def warm_start(base, c):
    # A wider first convolution starts exactly as D0 on the middle channel.
    model = UNet(c["width"], c["attention"], c["channels"])
    params = base.net.state_dict()
    kernel = params["down.0.0.weight"]
    params["down.0.0.weight"] = F.pad(kernel, (0, 0, 0, 0, 1, 1))
    model.load_state_dict(params)
    return model


def image_batch(x, device):
    return torch.from_numpy(x).permute(0, 3, 1, 2).to(device)


@torch.inference_mode()
def validate(net, x, y, device, c):
    ps, total = [], 0.0
    net.eval()
    for i in range(0, len(x), c["batch"]):
        sl = slice(i, i + c["batch"])
        logits = net(image_batch(x[sl], device))
        total += float(
            objective(logits, torch.from_numpy(y[sl, None]).to(device), c)
        ) * len(logits)
        ps.extend(
            cv2.resize(p, (256, 256)) for p in logits.sigmoid().cpu().numpy()[:, 0]
        )
    return total / len(x), np.stack(ps)


def development(rows):
    # Guard against patient leakage even if a new manifest were supplied.
    parts = [
        [r for r in rows if r["fold"] in folds] for folds in [(1, 2, 3, 4), (0,), (-1,)]
    ]
    groups = [{r["patient"] for r in part} for part in parts]
    if len(set.union(*groups)) != sum(map(len, groups)) or sum(map(len, parts)) != len(
        rows
    ):
        raise ValueError("Unexpected fold or patient overlap")
    return parts[:2]


def fit(device, refine=False):
    work = WORK if refine else INITIAL
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    base = Predictor.published()
    c = config(ROOT / "configs/round2.yaml")
    if (
        base.key != "D0"
        or base.cfg["manifest"] != load(SPLIT / "audit.json")["manifest"]
    ):
        raise ValueError("Expected original D0 and its patient split")
    c.update(
        base=base.sha,
        manifest=base.cfg["manifest"],
        width=base.cfg["width"],
        attention=True,
        fold=0,
        group="R2",
    )
    if refine:
        # Only the validation-selected weights of the first phase can be resumed.
        parent = load(INITIAL / "completed.json")
        if parent["best"] != digest(INITIAL / "best.pt") or c != load(
            INITIAL / "config.json"
        ):
            raise ValueError("First phase does not match the expected split or weights")
        c.update(config(ROOT / "configs/round2_refine.yaml"))
        c.update(parent=parent["best"], parent_epoch=parent["chosen"])
    if (work / "config.json").exists() and load(work / "config.json") != c:
        raise ValueError("Existing experiment differs. Use a fresh output directory.")
    if (OUT / "release.json").exists() or MODEL.exists():
        raise FileExistsError("Round two already frozen")
    save(work / "config.json", c)
    save(
        work / "env.json",
        {
            "device": device,
            "torch": str(torch.__version__),
            "system": platform.platform(),
        },
    )
    rows, _, masks = dataset()
    train, val = development(rows)
    print("Reading train / validation only", len(train), len(val), device, flush=True)
    x, y = tensors(train, masks, c["size"])
    vx, vy = tensors(val, masks, c["size"])
    truth = masks[[r["id"] for r in val]]
    p = sampler(train, c)
    torch.manual_seed(c["seed"])
    net = warm_start(base, c).to(device, memory_format=torch.channels_last)
    if refine:
        state = torch.load(INITIAL / "best.pt", map_location="cpu", weights_only=True)
        net.load_state_dict(state["model"])
    ema = deepcopy(net).cpu().eval().requires_grad_(False)
    opt = torch.optim.AdamW(
        net.parameters(), lr=c["lr"], weight_decay=c["weight_decay"], foreach=True
    )
    log, best, chosen = [], -1e9, 0
    last = work / "last.pt"
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["config"] != c:
            raise ValueError("Checkpoint mismatch")
        net.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["optim"])
        log, best, chosen = state["log"], state["best"], state["chosen"]
    for epoch in range(len(log) + 1, c["epochs"] + 1):
        if len(log) >= c["min_epochs"] and len(log) - chosen >= c["patience"]:
            break
        now = time.perf_counter()
        rng = np.random.default_rng(c["seed"] + epoch + (1000 if refine else 0))
        lr = c["lr"] * (
            0.1
            + 0.45 * (1 + math.cos(math.pi * min(1, (epoch - 1) / c["decay_epochs"])))
        )
        opt.param_groups[0]["lr"] = lr
        net.train()
        total = 0
        for idx in rng.choice(len(train), (c["steps"], c["batch"]), p=p):
            xx, yy = zip(*(augment(x[i], y[i], rng, c) for i in idx))
            opt.zero_grad(set_to_none=True)
            z = net(image_batch(np.stack(xx), device))
            loss = objective(z, torch.from_numpy(np.stack(yy)[:, None]).to(device), c)
            loss.backward()
            opt.step()
            total = total + loss.detach()
        # Average epoch checkpoints including BatchNorm running statistics.
        with torch.no_grad():
            live = net.state_dict()
            for k, v in ema.state_dict().items():
                src = live[k].cpu()
                if v.is_floating_point():
                    v.lerp_(src, 1 - c["ema"] if epoch > 1 else 1.0)
                else:
                    v.copy_(src)
        val_loss, prob = validate(deepcopy(ema).to(device), vx, vy, device, c)
        if not np.isfinite(prob).all():
            raise ValueError("Nonfinite validation probabilities")
        pred = np.stack([cleanup(q >= c["threshold"], c["area"]) for q in prob])
        stats = score_masks(val, pred, truth, c)
        item = dict(
            epoch=epoch,
            train=float(total) / c["steps"],
            val=val_loss,
            **stats,
            lr=lr,
            seconds=round(time.perf_counter() - now, 2),
        )
        log.append(item)
        if stats["score"] > best + c["min_delta"]:
            best, chosen = stats["score"], epoch
            save_pt(
                {"config": c, "model": ema.state_dict(), "epoch": epoch},
                work / "best.pt",
            )
        print(
            f"Epoch {epoch}  loss {item['train']:.4f}  val {val_loss:.4f}  dice {stats['dice']:.4f}  small {stats['small_dice']:.4f}  tiny {stats['tiny_hits']}/{stats['tiny_n']}  fpr {stats['fpr']:.4f}  best {chosen}  {item['seconds']}s",
            flush=True,
        )
        save_pt(
            {
                "config": c,
                "model": net.state_dict(),
                "ema": ema.state_dict(),
                "optim": opt.state_dict(),
                "log": log,
                "best": best,
                "chosen": chosen,
            },
            last,
        )
        table(work / "epochs.csv", log)
    save(
        work / "completed.json",
        {"epochs": len(log), "chosen": chosen, "best": digest(work / "best.pt")},
    )
    print("Training complete. Selected epoch", chosen, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("mps", "cpu", "cuda"))
    parser.add_argument("--refine", action="store_true")
    args = parser.parse_args()
    fit(args.device, args.refine)
