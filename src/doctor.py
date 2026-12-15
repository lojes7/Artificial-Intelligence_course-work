"""Readiness report for the shipped deliverables.

Run ``python -m src doctor`` to see which stages can run with the files that
are present and which ones need the raw Kaggle archive. The check reads and
hashes files, and performs one real inference over a public example slice; it
never downloads anything and never writes files.
"""

import platform
import sys

from .common import RESULT, ROOT, SPLIT, WEIGHT, config, digest, digest_csv, load, read
from .data import CACHE, RAW

CRITICAL = ("数据划分", "权重", "实验结果", "网页资源", "推理自检")


def collect():
    """Return (rows, ready); each row is (status, name, detail)."""
    rows = []

    def add(ok, name, detail):
        rows.append(("OK" if ok else "--", name, detail))
        return ok

    add(sys.version_info >= (3, 12), "Python", platform.python_version())

    try:
        import torch

        devices = ["cpu"]
        if torch.backends.mps.is_available():
            devices.append("mps")
        if torch.cuda.is_available():
            devices.append("cuda")
        add(True, "PyTorch", f"{torch.__version__}，可用设备: {', '.join(devices)}")
    except Exception as error:  # pragma: no cover - only on a broken install
        add(False, "PyTorch", f"导入失败: {error}")

    try:
        config()
        add(True, "配置", "configs/default.yaml")
    except Exception as error:
        add(False, "配置", f"读取失败: {error}")

    splits_ok = False
    try:
        audit = load(SPLIT / "audit.json")
        slices = read(SPLIT / "manifest.csv")
        patients = read(SPLIT / "patients.csv")
        splits_ok = (
            digest_csv(SPLIT / "manifest.csv") == audit["manifest"]
            and digest_csv(SPLIT / "patients.csv") == audit["patients"]
        )
        add(
            splits_ok,
            "数据划分",
            f"{len(slices)} 张切片 / {len(patients)} 位患者，哈希{'一致' if splits_ok else '不一致'}",
        )
    except Exception as error:
        add(False, "数据划分", f"读取失败: {error}")

    raw_ok = (RAW / "lgg.zip").is_file()
    add(
        raw_ok,
        "原始数据",
        "就绪" if raw_ok else "未提供；prepare 与重新训练需先下载 data/raw/lgg.zip",
    )
    cache_ok = all((CACHE / name).is_file() for name in ("flair.npy", "mask.npy"))
    add(
        cache_ok,
        "归一化缓存",
        "就绪" if cache_ok else "未提供；train、validate、evaluate、export 需先执行 prepare",
    )

    weights_ok = False
    detail = "缺少 results/release.json"
    try:
        release = load(RESULT / "release.json")
        selected = release["selected"]
        files = sorted(WEIGHT.glob("*.pt"))
        selected_ok = (
            (WEIGHT / (selected + ".pt")).is_file()
            and digest(WEIGHT / (selected + ".pt")) == release["weights"][selected]
        )
        weights_ok = selected_ok and len(files) >= 9
        detail = f"{len(files)} 个权重文件，发布权重 {selected} 校验{'一致' if selected_ok else '不一致'}"
    except Exception as error:
        detail = f"读取失败: {error}"
    add(weights_ok, "权重", detail)

    results_ok = False
    try:
        summary = load(RESULT / "summary.json")
        results_ok = {"test", "development", "cases"} <= set(summary)
        add(results_ok, "实验结果", f"{len(summary.get('cases', []))} 个病例，summary.json 可用")
    except Exception as error:
        add(False, "实验结果", f"读取失败: {error}")

    web_ok = all(
        (ROOT / "web" / name).is_file() for name in ("index.html", "app.js", "style.css")
    )
    add(web_ok, "网页资源", "web/index.html、app.js、style.css")

    smoke_ok = False
    smoke_detail = "跳过：权重或病例素材缺失"
    try:
        case = sorted((RESULT / "cases").glob("*-input.png"))[0]
        from .inference import Predictor

        meta, images = Predictor.published().single(case.read_bytes())
        smoke_ok = set(images) == {"original", "mask", "overlay"} and meta["pixels"] > 0
        smoke_detail = (
            f"{meta['model']} 对 {case.name} 推理成功：{meta['width']}×{meta['height']}，"
            f"{meta['pixels']} 个前景像素，后端耗时 {meta['elapsed_ms']} ms"
        )
    except Exception as error:
        smoke_detail = f"失败: {error}"
    add(smoke_ok, "推理自检", smoke_detail)

    ready = all(status == "OK" for status, name, _ in rows if name in CRITICAL)
    return rows, ready


def doctor():
    rows, ready = collect()
    print("FLAIR Lab 环境自检（只读，不修改任何文件）")
    for status, name, detail in rows:
        print(f"  {status:<2} {name:<8} {detail}")
    print()
    if ready:
        print("演示就绪：.venv/bin/python -m src serve")
        print("可直接运行：predict、verify、pytest、package。重新训练请先准备 data/raw/lgg.zip 并执行 prepare。")
    else:
        print("演示尚未就绪：请按上面标记为 -- 的项补齐文件后再启动。")
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(doctor())
