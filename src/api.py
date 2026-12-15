"""Local-only FastAPI presentation and bounded in-memory inference."""

import base64
import threading

import torch
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from .common import RESULT, ROOT, load
from .inference import LIMIT, Predictor, decode, gray, normalize, png


async def image_bytes(request):
    # Raw streaming avoids disk spooling even for oversized uploads.
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > LIMIT:
            raise HTTPException(413, "图片不能超过 8 MB")
        body.extend(chunk)
    return body


def preview_image(body, kind):
    return png(gray(normalize(decode(body, kind))))


def app_factory():
    # Serialize single-slice work to avoid thread-pool overhead.
    torch.set_num_threads(1)
    app = FastAPI(title="FLAIR Lab", docs_url=None, redoc_url=None)
    gate = threading.Lock()
    try:
        model = Predictor.published()
    except (OSError, ValueError, RuntimeError, KeyError, EOFError):
        model = None

    # A second release is optional. Never silently substitute the original model.
    try:
        second = Predictor.published(round2=True)
    except (OSError, ValueError, RuntimeError, KeyError, EOFError):
        second = None

    @app.get("/api/status")
    def status():
        return dict(
            ready=model is not None,
            version=model.sha[:12] if model else None,
            round2=second.sha[:12] if second else None,
        )

    @app.get("/api/round2")
    def comparison():
        # Serve aggregate scores only when they belong to both loaded models.
        path = RESULT / "round2/comparison.json"
        if not path.is_file() or not second or not model:
            raise HTTPException(404, "第二轮对照数据未就绪")
        scores = load(path)
        if scores["releases"] != {"D0": model.sha, "R2": second.sha}:
            raise HTTPException(409, "对照结果与当前权重不匹配")
        return scores

    @app.get("/api/round2/{name}")
    def figure(name: str):
        if name not in ("examples.png", "tiny.png"):
            raise HTTPException(404, "未找到对照图")
        path = RESULT / "round2" / name
        if not path.is_file():
            raise HTTPException(404, "对照图尚未生成")
        comparison()
        return FileResponse(path, media_type="image/png")

    @app.get("/api/summary")
    def summary():
        path = RESULT / "summary.json"
        if not path.is_file():
            raise HTTPException(503, "实验数据尚未导出")
        return FileResponse(path, headers={"Cache-Control": "no-store"})

    @app.post("/api/preview")
    async def preview(request: Request, kind: str = "auto"):
        try:
            raw = await run_in_threadpool(preview_image, await image_bytes(request), kind)
            return dict(original="data:image/png;base64," + base64.b64encode(raw).decode())
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/predict")
    async def predict(
        request: Request,
        kind: str = "auto",
        opacity: float = 0.48,
        key: str = Query(default="original", alias="model"),
    ):
        if key not in ("original", "D0", "R2"):
            raise HTTPException(422, "未知模型")
        selected = second if key == "R2" else model
        if selected is None or (key != "original" and selected.key != key):
            raise HTTPException(503, "权重未就绪或校验失败，暂时无法推理")
        if not 0 <= opacity <= 1:
            raise HTTPException(422, "透明度必须在 0 到 1 之间")
        body = await image_bytes(request)
        if not gate.acquire(blocking=False):
            raise HTTPException(429, "模型忙，请稍后再试")
        try:
            meta, images = await run_in_threadpool(selected.single, body, kind, opacity)
            return dict(
                **meta,
                **{
                    k: "data:image/png;base64," + base64.b64encode(v).decode()
                    for k, v in images.items()
                },
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        finally:
            gate.release()

    # Serve only exported public images and static assets, never weights or raw folders.
    app.mount("/cases", StaticFiles(directory=RESULT / "cases", check_dir=False))
    app.mount("/", StaticFiles(directory=ROOT / "web", html=True))
    return app
