"""Train from scratch using only development patients, with epoch-level recovery."""

import platform
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .common import RUN, SPLIT, WEIGHT, load, save, table
from .data import dataset
from .metrics import summarize
from .model import UNet, loss


def augment(x, y, rng, c):
    # One affine map for the image and its binary target. Gain only affects x.
    n = len(x)
    if rng.random() < c["flip"]:
        x, y = x[:, ::-1], y[:, ::-1]
    angle = rng.uniform(-c["rotation"], c["rotation"])
    mat = cv2.getRotationMatrix2D(((n - 1) / 2, (n - 1) / 2), angle, 1)
    x = cv2.warpAffine(x, mat, (n, n))
    y = cv2.warpAffine(y, mat, (n, n), flags=cv2.INTER_NEAREST)
    x *= 1 + rng.uniform(-c["gain"], c["gain"])
    return x.clip(0, 1), y


class Slices(Dataset):
    def __init__(self, rows, x, y, cfg, training):
        self.rows, self.cfg, self.training = rows, cfg, training
        n = cfg["size"]
        self.x = np.stack([cv2.resize(x[r["id"]], (n, n)) for r in rows])
        self.y = np.stack(
            [cv2.resize(y[r["id"]], (n, n), interpolation=cv2.INTER_NEAREST) for r in rows]
        )
        self.rng = np.random.default_rng(cfg["seed"])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        x, y = self.x[i], self.y[i]
        if self.training and self.cfg["augment"]:
            x, y = augment(x, y, self.rng, self.cfg)
        return x[None], y[None].astype("float32"), self.rows[i]["id"]


def save_pt(obj, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".part")
    torch.save(obj, tmp)
    tmp.replace(path)


def fit(data, cfg, group, fold, device, debug=False):
    c = dict(cfg, augment=True, attention=False)
    c.update(c.pop("groups")[group])
    c.update(group=group, fold=fold, manifest=load(SPLIT / "audit.json")["manifest"])
    if debug:
        c.update(epochs=80, batch=6, augment=False)
    key = f"{group}{fold}"
    root = RUN / "debug" if debug else RUN / group / f"F{fold}"
    ckpt = root / "last.pt"
    if (root / "config.json").exists() and load(root / "config.json") != c:
        raise ValueError(f"{root} configuration changed. Archive old runs first.")
    path = root / "debug.pt" if debug else WEIGHT / (key + ".pt")
    # Avoid rewriting finalized weights and invalidating a frozen SHA on resume.
    if not debug and path.exists() and (root / "epochs.csv").is_file():
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["config"] != c:
            raise ValueError("Saved model does not match the current experiment")
        print(key, "complete, skipping", flush=True)
        return
    save(root / "config.json", c)
    rows, x, y = data
    train = [r for r in rows if r["fold"] >= 0 and r["fold"] != fold]
    val = [r for r in rows if r["fold"] == fold]
    if debug:
        # Diagnostic only. Memorize four positive and two nonblank negative scans.
        train = (
            sorted(train, key=lambda r: -r["area"])[:4]
            + [r for r in train if r["area"] == 0 and x[r["id"]].any()][:2]
        )
        val = train
    a, b = Slices(train, x, y, c, True), Slices(val, x, y, c, False)
    target = np.stack([y[r["id"]] for r in val])
    sample = max(range(len(val)), key=lambda i: val[i]["area"])
    rng = torch.Generator()
    batches = DataLoader(a, batch_size=c["batch"], shuffle=True, generator=rng)
    checks = DataLoader(b, batch_size=c["batch"])
    torch.manual_seed(c["seed"])
    net = UNet(c["width"], c["attention"]).to(device, memory_format=torch.channels_last)
    optim = torch.optim.AdamW(
        net.parameters(), lr=c["lr"], weight_decay=c["weight_decay"], foreach=True
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, c["epochs"], eta_min=c["lr"] * 0.1)
    log = []
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        if state["config"] != c:
            raise ValueError("Incompatible checkpoint")
        net.load_state_dict(state["model"])
        optim.load_state_dict(state["optim"])
        sched.load_state_dict(state["sched"])
        log = state["log"]
    save(
        root / "env.json",
        dict(
            torch=str(torch.__version__),
            python=platform.python_version(),
            device=device,
            machine=platform.machine(),
            system=platform.platform(),
        ),
    )
    print(key, "debug" if debug else "training", len(train), len(val), device, flush=True)
    for epoch in range(len(log) + 1, c["epochs"] + 1):
        start = time.perf_counter()
        # Per-epoch seeds make resuming independent of skipped minibatches.
        rng.manual_seed(c["seed"] + epoch)
        a.rng = np.random.default_rng(c["seed"] + 10000 + epoch)
        net.train()
        total = 0
        for xx, yy, _ in batches:
            optim.zero_grad(set_to_none=True)
            val_loss = loss(net(xx.to(device)), yy.to(device), c["dice_weight"])
            val_loss.backward()
            optim.step()
            total = total + val_loss.detach() * len(xx)
        if debug and epoch % 10 != 0 and epoch != 1:
            sched.step()
            continue
        net.eval()
        valid = 0
        probabilities = []
        with torch.no_grad():
            for xx, yy, _ in checks:
                z = net(xx.to(device))
                valid = valid + loss(z, yy.to(device), c["dice_weight"]) * len(xx)
                probabilities.append(z.sigmoid().cpu().numpy()[:, 0])
        p = np.stack([cv2.resize(q, (256, 256)) for q in np.concatenate(probabilities)])
        pred = p >= c["threshold"]
        score, _, _ = summarize(val, pred, target)
        item = dict(
            epoch=epoch,
            train=float(total) / len(a),
            val=float(valid) / len(b),
            dice=score["dice"],
            iou=score["iou"],
            lr=optim.param_groups[0]["lr"],
            seconds=round(time.perf_counter() - start, 3),
        )
        log.append(item)
        print(
            key,
            epoch,
            "loss %.4f val %.4f dice %.4f time %.2fs"
            % (item["train"], item["val"], item["dice"], item["seconds"]),
            flush=True,
        )
        snap = np.hstack([x[val[sample]["id"]], target[sample], pred[sample]])
        cv2.imwrite(str(root / f"epoch-{epoch:02d}.png"), np.uint8(snap * 255))
        sched.step()
        if not debug:
            save_pt(
                dict(
                    config=c,
                    model=net.state_dict(),
                    optim=optim.state_dict(),
                    sched=sched.state_dict(),
                    log=log,
                ),
                ckpt,
            )
        table(root / "epochs.csv", log)
    save_pt(dict(config=c, model=net.state_dict()), path)
    if debug:
        reloaded = UNet(c["width"], c["attention"])
        reloaded.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
        if log[-1]["train"] >= log[0]["train"] or log[-1]["dice"] <= 0:
            raise RuntimeError("Tiny batch did not learn")


def train(cfg, group="all", fold=0, device="cpu", debug=False):
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    jobs = [(g, 0) for g in "CABED"] + [("C", i) for i in range(1, 5)]
    if group != "all":
        jobs = [(group, fold)]
    data = dataset()
    for g, k in jobs:
        fit(data, cfg, g, k, device, debug)
