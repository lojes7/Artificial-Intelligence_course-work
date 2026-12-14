"""Generate read-only case panels and a compact data file for the offline site."""

import cv2
import numpy as np

from .common import RESULT, RUN, SPLIT, WEIGHT, digest, load, read, save, table
from .data import RAW, dataset
from .inference import Predictor, entropy, gray, paint, png
from .metrics import scores
from .study import JOBS, MAIN
from .train import augment


def case_ids(slices, patients):
    # Keep empty slices out of the positive ranking. Never choose the model here.
    pos = sorted([s for s in slices if s["tp"] + s["fn"]], key=lambda s: s["dice"])
    ordered = sorted([s for s in patients if s["tp"] + s["fn"]], key=lambda s: s["dice"])
    if not pos:
        raise ValueError("No positive references")
    covers = []
    for j, label in [(len(ordered) // 2, "中位附近病例"), (-1, "最佳病例"), (0, "最低分病例")]:
        group = [s for s in pos if s["patient"] == ordered[j]["patient"]]
        covers.append((label, max(group, key=lambda s: s["tp"] + s["fn"])))
    covers.extend(
        [
            ("最高分切片", pos[-1]),
            ("最低分切片", pos[0]),
            ("漏分最多", max(pos, key=lambda s: s["fn"])),
            ("多分最多", max(pos, key=lambda s: s["fp"])),
        ]
    )
    empty = [s for s in slices if not s["tp"] + s["fn"]]
    if empty:
        covers.append(("空标注核查", max(empty, key=lambda s: s["fp"])))
    # A patient representative may also be the highest scoring slice.
    unique = {}
    for label, row in covers:
        if row["id"] in unique:
            label = unique[row["id"]][0] + " / " + label
        unique[row["id"]] = label, row
    return list(unique.values())


def panel(x, y, mask, p):
    # Cyan is prediction, amber is reference. Errors use exclusive colors.
    error = np.repeat(gray(x)[:, :, None], 3, axis=2)
    error[mask & ~y] = (235, 85, 107)
    error[y & ~mask] = (249, 182, 61)
    heat = cv2.applyColorMap(gray(entropy(p)), cv2.COLORMAP_INFERNO)[:, :, ::-1]
    return np.hstack(
        [
            np.repeat(gray(x)[:, :, None], 3, axis=2),
            paint(x, y, color=(249, 182, 61)),
            paint(x, mask),
            error,
            heat,
        ]
    )


def write_cases(folder, chosen, data, models, selected):
    folder.mkdir(exist_ok=True, parents=True)
    rows, x, y = data
    out = []
    for label, s in chosen:
        i = s["id"]
        t = y[i].astype(bool)
        # For uploads preserve the original intensities, not the contrast-enhanced preview.
        raw = cv2.imread(str(RAW / rows[i]["image"]), -1)[:, :, 1]
        (folder / f"{i}-input.png").write_bytes(png(raw))
        (folder / f"{i}-x.png").write_bytes(png(gray(x[i])))
        (folder / f"{i}-y.png").write_bytes(png(y[i] * 255))
        raw_scores = {}
        for key, m in models.items():
            p = m.predict([x[i]], normalized=True)[0]
            # Comparisons always use the unfiltered mask.
            mask = p >= m.cfg["threshold"]
            raw_scores[key] = scores((t & mask).sum(), (~t & mask).sum(), (t & ~mask).sum())
            (folder / f"{i}-{key}.png").write_bytes(png(np.uint8(mask) * 255))
            if key == selected:
                served = m.mask(p)
                (folder / f"{i}-result.png").write_bytes(png(np.uint8(served) * 255))
                (folder / f"{i}-panel.png").write_bytes(png(panel(x[i], t, served, p)))
                (folder / f"{i}-entropy.png").write_bytes(
                    png(cv2.applyColorMap(gray(entropy(p)), cv2.COLORMAP_INFERNO)[:, :, ::-1])
                )
        out.append(dict(label=label, raw=raw_scores, **s))
    return out


def inspect_train(data, cfg):
    rows, x, y = data
    train = [r for r in rows if r["fold"] > 0]
    pos = sorted([r for r in train if r["area"] > 0], key=lambda r: r["area"])
    neg = next(r for r in train if not r["area"] and x[r["id"]].max() > 0.5)
    rng = np.random.default_rng(cfg["seed"])
    pairs = []
    for row in [pos[-1], pos[len(pos) // 8], neg]:
        i = row["id"]
        a, b = augment(x[i], y[i], rng, cfg)
        pairs.append(np.hstack([paint(x[i], y[i].astype(bool)), paint(a, b.astype(bool))]))
    (SPLIT / "overlays.png").write_bytes(png(np.vstack(pairs)))


def numeric(path):
    return [{k: float(v) if v else None for k, v in row.items()} for row in read(path)]


def export():
    release = load(RESULT / "release.json")
    obj = load(RESULT / "test/scores.json")
    if obj["release"] != digest(RESULT / "release.json"):
        raise ValueError("Mismatched results")
    test = obj["scores"]
    dev = load(RESULT / "validation/selection.json")
    key = release["selected"]
    models = {k: Predictor(WEIGHT / (k + ".pt")) for k in MAIN}
    if any(models[k].sha != release["weights"][k] for k in MAIN):
        raise ValueError("Model changed")
    models[key].area = release["area"]
    data = dataset()
    slices = read(RESULT / "test/published/slices.csv")
    for s in slices:
        for name in ("tp", "fp", "fn", "slice", "id"):
            s[name] = int(s[name])
        for name in ("dice", "iou", "precision", "recall"):
            s[name] = float(s[name]) if s[name] else None
    chosen = case_ids(slices, test["published"]["patients"])
    # Show both outcomes of filtering without changing the validation-selected setting.
    before = {int(s["id"]): s for s in read(RESULT / "test" / key / "slices.csv")}
    for field, label in [("fp", "去除误报"), ("tp", "误删前景")]:

        def reduction(s):
            return int(before[s["id"]][field]) - s[field]

        example = max(slices, key=reduction)
        if reduction(example) > 0 and all(s["id"] != example["id"] for _, s in chosen):
            chosen.append((label, example))
    cases = write_cases(RESULT / "cases", chosen, data, models, key)
    inspect_train(data, release["config"])
    logs = {k: numeric(RUN / k[0] / ("F" + k[1]) / "epochs.csv") for k in JOBS}
    # One row per group for independently checking the JS-rendered comparison.
    rows = []
    for k in [*MAIN, "published"]:
        v = test[k]
        row = dict(group=k, **{a: b for a, b in v.items() if not isinstance(b, list)})
        if k == "published":
            row.update({a: test[key][a] for a in ("auc", "ap", "prevalence")})
        rows.append(row)
    table(RESULT / "test/comparison.csv", rows)
    save(
        RESULT / "summary.json",
        dict(
            test=test,
            development=dev,
            runs=logs,
            splits=load(SPLIT / "audit.json")["splits"],
            cases=cases,
            config=release["config"],
            version=release["weights"][key][:12],
        ),
    )
