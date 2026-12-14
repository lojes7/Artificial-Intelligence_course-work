"""Development-only selection, then a separate held-out evaluation."""

import platform
import time

import cv2
import numpy as np
import torch

from .common import RESULT, SPLIT, WEIGHT, digest, load, save, table
from .data import RAW, dataset, frame
from .inference import Predictor, cleanup, entropy
from .metrics import summarize

MAIN = [g + "0" for g in "ABCDE"]
CV = ["C" + str(i) for i in range(5)]
JOBS = MAIN + CV[1:]


def subset(data, k):
    rows, x, y = data
    part = [r for r in rows if r["fold"] == k]
    ids = [r["id"] for r in part]
    return part, x[ids], y[ids]


def check_inputs(c, testing=False):
    # All runs must use the same seed, split and budget. Only F0 may face the test set.
    audit = load(SPLIT / "audit.json")
    if c["seed"] != audit["seed"]:
        raise ValueError("Seed changed after prepare")
    hashes = {}
    for key in MAIN if testing else JOBS:
        model = Predictor(WEIGHT / (key + ".pt"))
        group, fold = key
        expected = dict(
            c,
            augment=True,
            attention=False,
            group=group,
            fold=int(fold),
            manifest=audit["manifest"],
        )
        expected.update(expected.pop("groups")[group])
        if model.cfg != expected:
            raise ValueError(f"Configuration changed for {key}")
        hashes[key] = model.sha
    return hashes


def infer(model, x):
    probs = np.empty(x.shape, np.float32)
    for start in range(0, len(x), 16):
        probs[start : start + 16] = model.predict(x[start : start + 16], normalized=True)
    if not np.isfinite(probs).all():
        raise ValueError("Nonfinite probabilities")
    return probs


def measure(folder, rows, pred, y):
    score, pats, slices = summarize(rows, pred, y)
    table(folder / "patients.csv", pats)
    table(folder / "slices.csv", slices)
    # Export the predictions themselves in manifest order as losslessly packed bits.
    np.savez_compressed(
        folder / "masks.npz",
        ids=np.array([r["id"] for r in rows]),
        width=pred.shape[-1],
        masks=np.packbits(pred, axis=-1),
    )
    save(folder / "metrics.json", score)
    return score, pats, slices


def curves(prob, target):
    # 16-bit bins bound memory while retaining continuous scores, never thresholded masks.
    counts = np.zeros((2, 65536), np.int64)
    for p, t in zip(prob, target):
        bins = np.uint16(np.rint(p * 65535))
        for k in (0, 1):
            counts[k] += np.bincount(bins[t == k], minlength=65536)
    fp, tp = np.c_[np.zeros(2), counts[:, ::-1]].cumsum(axis=1)
    fpr, rec = fp / fp[-1], tp / tp[-1]
    prec = np.divide(tp, tp + fp, out=np.ones_like(tp), where=tp + fp != 0)
    idx = np.unique(
        np.r_[
            np.searchsorted(rec, np.linspace(0, 1, 181)),
            np.searchsorted(fpr, np.linspace(0, 1, 181)),
            65536,
        ]
    )
    return dict(
        auc=float(np.trapezoid(rec, fpr)),
        ap=float(np.sum(np.diff(rec) * prec[1:])),
        prevalence=float(tp[-1] / (tp[-1] + fp[-1])),
        roc=np.c_[fpr[idx], rec[idx]].round(6).tolist(),
        pr=np.c_[rec[idx], prec[idx]].round(6).tolist(),
    )


def uncertainty(p, pred, y):
    sums = np.zeros(2)
    n = np.zeros(2)
    for prob, mask, target in zip(p, pred, y):
        h = entropy(prob)
        wrong = mask != target
        for i, sel in enumerate([~wrong, wrong]):
            sums[i] += h[sel].sum(dtype=np.float64)
            n[i] += int(sel.sum())
    return {
        key: float(sums[i] / n[i]) if n[i] else None for i, key in enumerate(["correct", "wrong"])
    }


def stress(model, rows, x, y, clean, c):
    rng = np.random.default_rng(c["seed"])
    out = []
    for kind, levels in [("noise", c["noise"]), ("shift", c["shift"])]:
        for level in levels:
            if kind == "noise":
                trial = (x + level * rng.standard_normal(x.shape, dtype=np.float32)).clip(0, 1)
                target, ref = y, clean
            else:
                # Shift horizontally and discard the exposed border in both comparisons.
                trial = np.roll(x, level, axis=2)
                edge = slice(0, level) if level > 0 else slice(level, None)
                trial[:, :, edge] = 0
                target = np.roll(y, level, axis=2)
                ref = np.roll(clean, level, axis=2)
                target[:, :, edge] = 0
                ref[:, :, edge] = 0
            masks = np.stack([model.mask(p) for p in infer(model, trial)])
            if kind == "shift":
                masks[:, :, edge] = 0
            base = summarize(rows, ref, target)[0]
            score = summarize(rows, masks, target)[0]
            out.append(
                dict(
                    kind=kind,
                    level=level,
                    dice=score["dice"],
                    iou=score["iou"],
                    base=base["dice"],
                    base_iou=base["iou"],
                    drop=base["dice"] - score["dice"],
                    drop_iou=base["iou"] - score["iou"],
                )
            )
    return out


def latency(key, x, data):
    # CPU batch one. End-to-end includes image decoding and encoding, not HTTP.
    t = time.perf_counter()
    m = Predictor(WEIGHT / (key + ".pt"))
    startup = (time.perf_counter() - t) * 1000
    inp = frame(x, m.cfg["size"])[0][None]
    forward, full = [], []
    for i in range(110):
        t = time.perf_counter()
        m.forward(inp)
        t2 = time.perf_counter()
        m.single(data)
        if i >= 10:
            forward.append((t2 - t) * 1000)
            full.append((time.perf_counter() - t2) * 1000)
    return dict(
        params=sum(w.numel() for w in m.net.parameters()),
        bytes=(WEIGHT / (key + ".pt")).stat().st_size,
        startup=startup,
        forward=np.percentile(forward, [50, 95]).tolist(),
        total=np.percentile(full, [50, 95]).tolist(),
    )


def validate(c):
    torch.set_num_threads(3)
    hashes = check_inputs(c)
    data = dataset()
    path = RESULT / "validation"
    if (RESULT / "release.json").exists():
        # Timing noise must not invalidate a completed release on a rerun.
        if load(path / "selection.json")["weights"] != hashes:
            raise ValueError("Weights changed. Select a new FLAIR_OUTPUT.")
        freeze(c)
        print("Already frozen. Use a fresh FLAIR_OUTPUT for a new validation.")
        return
    scores, params = {}, {}
    oof = []
    for key in JOBS:
        m = Predictor(WEIGHT / (key + ".pt"))
        rows, x, y = subset(data, int(key[1]))
        prob = infer(m, x)
        raw = prob >= c["threshold"]
        scores[key], pats, _ = measure(path / key, rows, raw, y)
        scores[key].update(max_probability=float(prob.max()), positive_pixels=int(raw.sum()))
        params[key] = sum(p.numel() for p in m.net.parameters())
        if key in CV:
            oof.extend(dict(**s, fold=int(key[1])) for s in pats)
        print("validation", key, scores[key]["dice"], flush=True)
    if len(oof) != len({s["patient"] for s in oof}) or len(oof) != len(
        {r["patient"] for r in data[0] if r["fold"] >= 0}
    ):
        raise ValueError("Incomplete or duplicate OOF coverage")
    table(path / "oof.csv", oof)
    selected = max(MAIN, key=lambda k: (scores[k]["dice"], -params[k]))
    m = Predictor(WEIGHT / (selected + ".pt"))
    rows, x, y = subset(data, 0)
    prob = infer(m, x)
    raw = prob >= c["threshold"]
    area_scores = []
    for area in c["areas"]:
        pred = np.stack([cleanup(p, area) for p in raw])
        metrics = summarize(rows, pred, y)[0]
        # Among connected ground-truth components of <=64 pixels, count complete misses.
        small = miss = 0
        for gt, pm in zip(y, pred):
            _, lab, stats, _ = cv2.connectedComponentsWithStats(gt, connectivity=8)
            regions = np.where(stats[1:, cv2.CC_STAT_AREA] <= 64)[0] + 1
            small += len(regions)
            miss += len(np.setdiff1d(regions, np.unique(lab[pm])))
        area_scores.append(dict(area=area, miss=miss, small=small, **metrics))
    m.area = max(area_scores, key=lambda item: (item["dice"], -item["area"]))["area"]
    clean = np.stack([m.mask(p) for p in prob])
    checks = stress(m, rows, x, y, clean, c)
    table(path / "stress.csv", checks)
    table(path / "postprocess.csv", area_scores)
    i = max(range(len(rows)), key=lambda j: rows[j]["area"])
    bench = {
        k: latency(k, x[i], (RAW / rows[i]["image"]).read_bytes())
        for k in sorted({"C0", "E0", selected})
    }
    cv = [scores[k]["dice"] for k in CV]
    stats = dict(
        mean=float(np.mean(cv)),
        std=float(np.std(cv, ddof=1)),
        pooled=float(np.mean([s["dice"] for s in oof if s["tp"] + s["fn"] > 0])),
        n=len(oof),
    )
    result = dict(
        scores=scores,
        cv=stats,
        params=params,
        weights=hashes,
        selected=selected,
        area=m.area,
        areas=area_scores,
        entropy=uncertainty(prob, clean, y),
        stress=checks,
        latency=bench,
        device=platform.machine() + " CPU · 3 threads",
    )
    save(path / "selection.json", result)
    print("selected", selected, "area", m.area, flush=True)


def freeze(c):
    hashes = check_inputs(c)
    path = RESULT / "validation/selection.json"
    dev = load(path)
    if dev["weights"] != hashes:
        raise ValueError("Validation weights changed")
    key = dev["selected"]
    release = dict(
        selected=key,
        area=dev["area"],
        weights={k: hashes[k] for k in MAIN},
        config=Predictor(WEIGHT / (key + ".pt")).cfg,
        validation=digest(path),
        preprocessing="FLAIR index 1 / nonzero p1-p99 / letterbox / bilinear / v1",
    )
    dest = RESULT / "release.json"
    if dest.exists() and load(dest) != release:
        raise ValueError("Existing frozen release differs. Keep a separate experiment directory.")
    save(dest, release)


def evaluate(c):
    torch.set_num_threads(3)
    r = load(RESULT / "release.json")
    if (
        check_inputs(c, True) != r["weights"]
        or digest(RESULT / "validation/selection.json") != r["validation"]
    ):
        raise ValueError("Frozen weights or validation changed")
    model = Predictor.published()
    rows, x, y = subset(dataset(), -1)
    path = RESULT / "test"
    summary = {}
    for key in MAIN:
        prob = infer(Predictor(WEIGHT / (key + ".pt")), x)
        score, pats, _ = measure(path / key, rows, prob >= c["threshold"], y)
        summary[key] = dict(**score, patients=pats, **curves(prob, y))
        print("held out", key, score["dice"], flush=True)
        if key == model.key:
            pred = np.stack([model.mask(p) for p in prob])
            deployed, pats, _ = measure(path / "published", rows, pred, y)
            summary["published"] = dict(**deployed, patients=pats)
    # Persist all paired comparisons using a fixed patient list.
    paired = []
    for lhs, rhs in [("C0", "A0"), ("C0", "B0"), ("D0", "C0"), ("E0", "C0")]:
        for a, b in zip(summary[lhs]["patients"], summary[rhs]["patients"], strict=True):
            if a["patient"] != b["patient"]:
                raise ValueError("Mismatched patient")
            if a["tp"] + a["fn"]:
                paired.append(
                    dict(
                        comparison=lhs + "-" + rhs,
                        patient=a["patient"],
                        dice=a["dice"] - b["dice"],
                        iou=a["iou"] - b["iou"],
                    )
                )
    table(path / "paired.csv", paired)
    save(path / "scores.json", dict(release=digest(RESULT / "release.json"), scores=summary))
