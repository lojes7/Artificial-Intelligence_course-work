"""Verify the Kaggle archive and prepare patient-level folds and FLAIR arrays."""

import collections
import hashlib
import random
import re
import zipfile
import zlib

import cv2
import numpy as np

from .common import DATA, SPLIT, digest, digest_csv, load, read, save, table

ARCHIVE = "cac105de01272f0ca28dc56178f8d164a7df85d118a5b4baca388d6bcb4e854e"
RAW = DATA / "raw"
CACHE = DATA / "cache"


def unpack():
    # Kaggle v2 packs the same tree twice. Compare the ZIP directory entries.
    archive = RAW / "lgg.zip"
    if digest(archive) != ARCHIVE:
        raise ValueError("Expected the unmodified Kaggle v2 ZIP")
    with zipfile.ZipFile(archive) as z:
        files = {x.filename: (x.file_size, x.CRC) for x in z.infolist()}
        names = sorted(k for k in files if k.startswith("kaggle_3m/"))
        if len(names) * 2 != len(z.infolist()) or any(
            files[n] != files.get("lgg-mri-segmentation/" + n) for n in names
        ):
            raise ValueError("Unexpected duplicate directory structure")
        for name in names:
            if not (RAW / name).is_file():
                z.extract(name, RAW)
            elif zlib.crc32((RAW / name).read_bytes()) != files[name][1]:
                raise ValueError("Local raw data differs from archive: " + name)
        return [n for n in names if n.endswith(".tif")]


def normalize(image):
    # The middle channel is FLAIR in both RGB and BGR decoding.
    x = image[..., 1] if image.ndim == 3 else image
    nz = x[x > 0]
    if not nz.size:
        return np.zeros_like(x, dtype=np.float32)
    lo, hi = np.percentile(nz, [1, 99])
    if hi <= lo:
        lo, hi = 0, nz.max()
    return np.clip((x.astype(np.float32) - float(lo)) / float(hi - lo), 0, 1)


def rgb_normalize(im):
    # TIFF order is Pillow RGB. A grayscale upload uses the trained fallback path.
    if im.ndim == 2:
        return np.repeat(normalize(im)[..., None], 3, axis=2)
    return np.stack([normalize(im[..., i]) for i in range(3)], -1)


def frame(x, size, mask=False):
    h, w = x.shape[:2]
    s = size / max(h, w)
    a, b = max(1, round(h * s)), max(1, round(w * s))
    i, j = (size - a) // 2, (size - b) // 2
    y = np.zeros((size, size, *x.shape[2:]), x.dtype)
    y[i : i + a, j : j + b] = cv2.resize(
        x, (b, a), interpolation=cv2.INTER_NEAREST if mask else cv2.INTER_LINEAR
    )
    return y, (i, j, a, b, h, w)


def restore(p, transform):
    i, j, a, b, h, w = transform
    return cv2.resize(p[i : i + a, j : j + b], (w, h), interpolation=cv2.INTER_LINEAR)


def assign(stats, seed, fraction):
    # Distribute quartiles of positive slice ratio across the holdout and five folds.
    rng = random.Random(seed)
    ordered = sorted(stats, key=lambda p: (stats[p][0] / stats[p][1], p))
    out, cursor, reserved = {}, 0, 0
    for k in range(4):
        lo, hi = round(len(ordered) * k / 4), round(len(ordered) * (k + 1) / 4)
        group = ordered[lo:hi]
        rng.shuffle(group)
        n = round(hi * fraction) - reserved
        reserved += n
        for idx, p in enumerate(group):
            if idx < n:
                out[p] = -1
            else:
                out[p] = cursor % 5
                cursor += 1
    return out


def prepare(cfg):
    names = unpack()
    if set(names) != {str(p.relative_to(RAW)) for p in (RAW / "kaggle_3m").rglob("*.tif")}:
        raise ValueError("Raw tree differs from ZIP directory")
    pairs = [n for n in names if not n.endswith("_mask.tif")]
    if set(names) - set(pairs) != {n[:-4] + "_mask.tif" for n in pairs}:
        raise ValueError("Unpaired masks or images")
    pairs.sort(key=lambda n: (n.rsplit("_", 1)[0], int(n.rsplit("_", 1)[1][:-4])))
    CACHE.mkdir(parents=True, exist_ok=True)
    # Preserve normalized inputs as float32 to match uncached single-image inference.
    x = np.lib.format.open_memmap(
        CACHE / "flair.npy", mode="w+", dtype="float32", shape=(len(pairs), 256, 256)
    )
    y = np.lib.format.open_memmap(CACHE / "mask.npy", mode="w+", dtype="uint8", shape=x.shape)
    rows, blank, seen, dup = [], [], {}, []
    stats = collections.defaultdict(lambda: [0, 0])
    for i, n in enumerate(pairs):
        path = RAW / n
        patient, date, num = re.fullmatch(r"(TCGA_[^_]+_[^_]+)_(\d+)_(\d+)", path.stem).groups()
        mn = n[:-4] + "_mask.tif"
        im = cv2.imread(str(path), -1)
        m = cv2.imread(str(RAW / mn), -1)
        if (
            im is None
            or m is None
            or im.shape != (256, 256, 3)
            or m.shape != (256, 256)
            or im.dtype != "uint8"
            or m.dtype != "uint8"
        ):
            raise ValueError(n)
        if np.any((m != 0) & (m != 255)):
            raise ValueError("Mask is not 0/255: " + mn)
        x[i], y[i] = normalize(im), m > 0
        sha = hashlib.sha256(im[:, :, 1].tobytes()).hexdigest()
        if not x[i].any():
            blank.append(i)
        elif sha in seen:
            dup.append([seen[sha], i])
        else:
            seen[sha] = i
        area = int(y[i].sum())
        stats[patient][0] += int(area > 0)
        stats[patient][1] += 1
        rows.append(
            dict(
                id=i,
                patient=patient,
                date=date,
                slice=int(num),
                image=n,
                mask=mn,
                shape="256x256x3",
                dtype="uint8",
                labels="0/255" if area else "0",
                area=area,
                flair_sha256=sha,
            )
        )
    x.flush()
    y.flush()
    folds = assign(stats, cfg["seed"], cfg["test_fraction"])
    if any(rows[a]["patient"] != rows[b]["patient"] for a, b in dup):
        raise ValueError(f"Nonblank duplicate across participants: {dup}")
    for r in rows:
        r["fold"] = folds[r["patient"]]
    table(SPLIT / "manifest.csv", rows)
    table(
        SPLIT / "patients.csv",
        [
            dict(patient=p, fold=folds[p], positive=a, slices=b)
            for p, (a, b) in sorted(stats.items())
        ],
    )
    summary = {}
    for name, foldset in dict(train=[1, 2, 3, 4], validation=[0], test=[-1]).items():
        part = [r for r in rows if r["fold"] in foldset]
        summary[name] = dict(
            patients=len({r["patient"] for r in part}),
            slices=len(part),
            empty=sum(r["area"] == 0 for r in part),
            fraction=sum(r["area"] for r in part) / (65536 * len(part)),
        )
    audit = dict(
        source="mateuszbuda/lgg-mri-segmentation",
        version=2,
        archive=ARCHIVE,
        excluded_copy="lgg-mri-segmentation/kaggle_3m",
        seed=cfg["seed"],
        manifest=digest(SPLIT / "manifest.csv"),
        patients=digest(SPLIT / "patients.csv"),
        splits=summary,
        blank=blank,
        duplicates=dup,
    )
    save(SPLIT / "audit.json", audit)
    print(summary, "blank", len(blank), "duplicates", len(dup), flush=True)


def dataset():
    audit = load(SPLIT / "audit.json")
    if audit["manifest"] != digest_csv(SPLIT / "manifest.csv") or audit["patients"] != digest_csv(
        SPLIT / "patients.csv"
    ):
        raise ValueError("Split changed")
    rows = read(SPLIT / "manifest.csv")
    for r in rows:
        for k in ("id", "slice", "fold", "area"):
            r[k] = int(r[k])
    return (
        rows,
        np.load(CACHE / "flair.npy", mmap_mode="r"),
        np.load(CACHE / "mask.npy", mmap_mode="r"),
    )
