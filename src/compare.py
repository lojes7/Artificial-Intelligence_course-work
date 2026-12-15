"""Select R2 on validation only, then compare frozen releases on matched slices."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from .common import RESULT, SPLIT, digest, load, save, table
from .data import dataset
from .inference import Predictor, cleanup
from .round2 import MODEL, OUT, WORK, development, read_image, score_masks
from .study import measure
from .train import save_pt


def probabilities(model, part, flair, gray_only=False, device="cpu"):
    # Holdout runs always use single-image CPU inference, matching the web app.
    testing = any(r["fold"] == -1 for r in part)
    model.net.to("cpu" if testing else device)
    count = 1 if testing else (4 if device == "cpu" else 24)
    for i in range(0, len(part), count):
        batch = part[i : i + count]
        images = flair[[r["id"] for r in batch]]
        if model.channels == 3:
            if gray_only:
                images = np.repeat(images[..., None], 3, axis=3)
            else:
                x = np.stack([read_image(r) for r in batch])
                if not np.array_equal(x[..., 1], images):
                    raise ValueError("TIFF / FLAIR cache mismatch")
                images = x
        for p in model.predict(images, normalized=True):
            if not np.isfinite(p).all():
                raise ValueError("Nonfinite probability")
            yield p


def calibrate(part, prob, y, c):
    # No test index is accepted here. Use the same ranking as early stopping.
    if not part or any(r["fold"] != 0 for r in part):
        raise ValueError("Calibration requires validation only")
    grid = []
    for t in c["thresholds"]:
        binary = prob >= t
        for area in c["areas"]:
            pred = np.stack([cleanup(b, area) for b in binary]) if area else binary
            grid.append({"threshold": t, "area": area, **score_masks(part, pred, y, c)})
    eligible = [r for r in grid if r["fpr"] <= c["max_empty_fpr"] and r["dice"] > 0]
    if not eligible:
        raise ValueError("Validation FPR constraint not met")
    return grid, max(eligible, key=lambda r: (r["score"], r["dice"], -r["area"]))


def freeze(device="cpu"):
    # Bind the selected weights, calibration table and original split before evaluation.
    dest = OUT / "release.json"
    if dest.exists():
        Predictor.published(round2=True)
        print("Keeping frozen R2", flush=True)
        return
    completed = load(WORK / "completed.json")
    best = WORK / "best.pt"
    if digest(best) != completed["best"]:
        raise ValueError("Selected checkpoint changed")
    checkpoint = torch.load(best, map_location="cpu", weights_only=True)
    c = checkpoint["config"]
    if (
        c != load(WORK / "config.json")
        or c["base"] != Predictor.published().sha
        or c["manifest"] != load(SPLIT / "audit.json")["manifest"]
        or checkpoint["epoch"] != completed["chosen"]
    ):
        raise ValueError("Training provenance mismatch")
    rows, flair, masks = dataset()
    _, part = development(rows)
    y = masks[[r["id"] for r in part]]
    prob = np.stack(list(probabilities(Predictor(best), part, flair, device=device)))
    print("Calibrating with", len(part), "validation slices", flush=True)
    grid, selected = calibrate(part, prob, y, c)
    table(OUT / "validation_grid.csv", grid)
    save(
        OUT / "selection.json",
        {
            "epoch": completed["chosen"],
            "device": device,
            "selected": selected,
            "grid": grid,
        },
    )
    c.update(threshold=selected["threshold"], area=selected["area"])
    if MODEL.exists():
        old = torch.load(MODEL, map_location="cpu", weights_only=True)
        if old["config"] != c or any(
            not torch.equal(t, old["model"][k]) for k, t in checkpoint["model"].items()
        ):
            raise FileExistsError("Refusing to overwrite R2 weights")
    else:
        save_pt(checkpoint, MODEL)
    save(
        dest,
        {
            "selected": "R2",
            "weights": {"R2": digest(MODEL)},
            "config": c,
            "area": c["area"],
            "epoch": completed["chosen"],
            "validation": digest(OUT / "selection.json"),
            "preprocessing": "Pillow RGB, nonzero p1-p99 per channel, letterbox, bilinear. Grayscale replicated.",
        },
    )
    print("Frozen R2", completed["chosen"], selected, flush=True)


def bands(slices):
    # Denominators refer to whole slices, not individual connected lesions.
    out = {}
    for name, lo, hi in [
        ("tiny", 1, 256),
        ("medium", 257, 1000),
        ("small", 1, 1000),
        ("large", 1001, 65536),
        ("positive", 1, 65536),
    ]:
        group = [s for s in slices if lo <= s["tp"] + s["fn"] <= hi]
        if group:
            out[name] = {
                "n": len(group),
                "patients": len({s["patient"] for s in group}),
                "miss": sum(s["tp"] == 0 for s in group),
                "empty_prediction": sum(s["tp"] + s["fp"] == 0 for s in group),
                "low_dice": sum(s["dice"] < 0.5 for s in group),
                "dice": float(np.mean([s["dice"] for s in group])),
                "recall": float(np.mean([s["recall"] for s in group])),
            }
    return out


def paired(a, b, part=None):
    # Empty/empty has no defined Dice and must never raise the average.
    pairs = []
    for i, (old, new) in enumerate(zip(a, b, strict=True)):
        if old["patient"] != new["patient"] or old.get("id") != new.get("id"):
            raise ValueError("Unpaired comparison")
        row = {"patient": old["patient"]}
        if part is not None:
            row.update(
                id=old["id"], slice=old["slice"], image=Path(part[i]["image"]).name
            )
        row.update(area=old["tp"] + old["fn"])
        for key in ("dice", "iou", "recall", "tp", "fp", "fn"):
            row["D0_" + key], row["R2_" + key] = old[key], new[key]
        row["delta"] = new["dice"] - old["dice"] if row["area"] else None
        pairs.append(row)
    return pairs


def statistics(patients, slices):
    # Bootstrap paired patients, never correlated slices from the same patient.
    diff = np.array([r["delta"] for r in patients if r["area"]])
    rng = np.random.default_rng(2026)
    boot = rng.choice(diff, size=(20000, len(diff))).mean(axis=1)
    result = {
        "delta": float(diff.mean()),
        "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
        "improved": int((diff > 0).sum()),
        "declined": int((diff < 0).sum()),
    }
    for key, lo, hi in [("tiny", 1, 256), ("small", 1, 1000), ("positive", 1, 65536)]:
        pos = [r for r in slices if lo <= r["area"] <= hi]
        result[key] = {
            "recovered": sum(r["D0_tp"] == 0 < r["R2_tp"] for r in pos),
            "lost": sum(r["R2_tp"] == 0 < r["D0_tp"] for r in pos),
        }
    return result


def evaluate(device="cpu"):
    # Abort before loading test data if either release or its selection was changed.
    old, new = Predictor.published(), Predictor.published(round2=True)
    if (
        new.cfg["base"] != old.sha
        or new.cfg["manifest"] != old.cfg["manifest"]
        or new.cfg["manifest"] != load(SPLIT / "audit.json")["manifest"]
        or digest(OUT / "selection.json") != load(OUT / "release.json")["validation"]
        or digest(RESULT / "validation/selection.json")
        != load(RESULT / "release.json")["validation"]
    ):
        raise ValueError("Frozen selection mismatch")
    rows, flair, masks = dataset()
    train, val = development(rows)
    overview, groups = [], []
    summary = {
        "releases": {"D0": old.sha, "R2": new.sha},
        "development_device": device,
        "test_device": "cpu",
    }
    for name, part in [
        ("validation", val),
        ("test", [r for r in rows if r["fold"] == -1]),
        ("train", train),
    ]:
        truth = masks[[r["id"] for r in part]]
        folder = OUT / name
        records = {}
        jobs = [(old, False), (new, False)]
        if name == "test":
            # Quantify the web's grayscale fallback without changing any settings.
            jobs.append((new, True))
        for model, gray in jobs:
            key = "R2_gray" if gray else model.key
            pred = np.stack(
                [model.mask(p) for p in probabilities(model, part, flair, gray, device)]
            )
            if name == "test" and key == "D0":
                with np.load(RESULT / "test/published/masks.npz") as archive:
                    if not np.array_equal(
                        archive["ids"], [r["id"] for r in part]
                    ) or not np.array_equal(
                        archive["masks"], np.packbits(pred, axis=-1)
                    ):
                        raise ValueError("Original test masks changed")
            stats, pats, slices = measure(folder / key, part, pred, truth)
            band = bands(slices)
            line = {
                "split": name,
                "model": key,
                "patients": stats["n"],
                "slices": len(part),
                **{
                    k: stats[k]
                    for k in (
                        "dice",
                        "dice_median",
                        "iou",
                        "recall",
                        "precision",
                        "empty",
                        "fpr_empty",
                    )
                },
                "false_positives": stats["empty"] - stats["correct_empty"],
                "patients_below_half": sum(
                    s["dice"] < 0.5 for s in pats if s["tp"] + s["fn"]
                ),
                "positive_miss": band["positive"]["miss"],
                "tiny_miss": band["tiny"]["miss"],
                "small_miss": band["small"]["miss"],
            }
            print(line, flush=True)
            overview.append(line)
            groups.extend(
                {"split": name, "model": key, "band": k, **v} for k, v in band.items()
            )
            records[key] = (pats, slices)
        patients = paired(records["D0"][0], records["R2"][0])
        slices = paired(records["D0"][1], records["R2"][1], part)
        table(folder / "paired_patients.csv", patients)
        table(folder / "paired_slices.csv", slices)
        summary[name] = statistics(patients, slices)
    table(OUT / "comparison.csv", overview)
    table(OUT / "by_area.csv", groups)
    save(OUT / "comparison.json", {**summary, "scores": overview, "by_area": groups})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "evaluate"])
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    parser.add_argument(
        "--development-device", choices=["cpu", "mps", "cuda"], default="cpu"
    )
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(args.development_device)
    else:
        evaluate(args.development_device)
