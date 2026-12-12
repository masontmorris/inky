"""FastAPI server for Inkling-2-Mini-Base Loom."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
import secrets
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.datastructures import Headers
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from engine import InklingLoomEngine, MODEL_ID, SampleParams
import store


engine = InklingLoomEngine(model_id=os.environ.get("INKLING_MODEL_ID", MODEL_ID))

gpu_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="llama-gpu")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model on the persistent GPU thread on startup
    if os.environ.get("INKLING_LAZY_LOAD", "0") != "1":
        gpu_executor.submit(_safe_load_model)
    yield
    if engine.model:
        await asyncio.get_running_loop().run_in_executor(gpu_executor, engine.model.close)
    gpu_executor.shutdown(wait=False)


def _safe_load_model() -> None:
    try:
        engine.load_model()
    except Exception as exc:
        print(f"[inky] Failed to load model: {exc}", flush=True)


mode = os.getenv("INKY_REMOTE_MODE", "local")
remote = mode in {"server", "tailscale"}
app = FastAPI(title="Inky", lifespan=lifespan, openapi_url=None if remote else "/openapi.json")


class Pairing:
    """Authenticate before consuming request bodies, preserving SSE disconnects."""

    def __init__(self, app, key):
        self.app = app
        self.expected = ("Bearer " + key).encode()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"].startswith("/api/"):
            supplied = Headers(scope=scope).get("authorization", "").encode("latin-1")
            if not secrets.compare_digest(self.expected, supplied):
                response = JSONResponse(
                    {"detail": "Pairing required"}, status_code=401,
                    headers={"WWW-Authenticate": "Bearer", "Cache-Control": "no-store"},
                )
                return await response(scope, receive, send)
        await self.app(scope, receive, send)


if remote:
    key = os.getenv("INKY_PAIR_KEY", "")
    if not re.fullmatch(r"[A-Za-z0-9_-]{20,128}", key):
        raise RuntimeError("Remote mode requires a valid INKY_PAIR_KEY")
    app.add_middleware(Pairing, key=key)
else:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )


class GenerateRequest(BaseModel):
    prompt: str = ""
    n: int = Field(default=4, ge=1, le=8)
    maxTokens: int = Field(default=80, ge=1, le=1024)
    temperature: float = Field(default=0.85, ge=0.0, le=3.0)
    topP: float = Field(default=0.95, ge=0.0, le=1.0)
    minP: float = Field(default=0.03, ge=0.0, le=1.0)
    topK: int = Field(default=0, ge=0, le=500)
    repetitionPenalty: float = Field(default=1.0, ge=0.5, le=2.0)
    topLogprobs: int = Field(default=10, ge=1, le=32)
    numPasses: int = Field(default=3, ge=1, le=6)
    loopAlpha: float = Field(default=0.0, ge=-1.5, le=2.0)
    mode: str = Field(default="normal")  # "normal" | "loop_race"
    stopStrings: list[str] = Field(default_factory=list)
    seed: int | None = None
    forcedFirstTokenId: int | None = None
    prependBos: bool = True


class HorizonRequest(BaseModel):
    prompt: str = ""
    k: int = Field(default=4, ge=1, le=8)
    rolloutTokens: int = Field(default=9, ge=1, le=20)
    numPasses: int = Field(default=3, ge=1, le=6)
    includeLoopDelta: bool = True
    prependBos: bool = True


class LoopDiffRequest(BaseModel):
    prefix: str = ""
    tokenIds: list[int] = Field(default_factory=list)
    prependBos: bool = True


class ConeRequest(BaseModel):
    prompt: str = ""
    depth: int = Field(default=3, ge=1, le=4)
    maxChildren: int = Field(default=3, ge=1, le=5)
    topP: float = Field(default=0.85, ge=0.1, le=1.0)
    numPasses: int = Field(default=3, ge=1, le=6)
    prependBos: bool = True


class ProbeRequest(BaseModel):
    prompt: str = ""
    topK: int = Field(default=12, ge=1, le=32)
    loopLens: bool = False
    numPasses: int = Field(default=3, ge=1, le=6)
    prependBos: bool = True


class TokenizeRequest(BaseModel):
    text: str = ""
    prependBos: bool = False


class CreateTreeRequest(BaseModel):
    title: str = "Untitled Loom"
    rootText: str = ""


@app.get("/api/status")
async def api_status() -> dict[str, Any]:
    return engine.get_status()


@app.post("/api/model/load")
async def api_load_model() -> dict[str, Any]:
    if engine.status in ("idle", "error"):
        gpu_executor.submit(_safe_load_model)
    return engine.get_status()


@app.post("/api/cache/clear")
async def api_clear_cache() -> dict[str, Any]:
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(gpu_executor, engine.prefix_cache.clear)
    return engine.get_status()


@app.post("/api/tokenize")
async def api_tokenize(req: TokenizeRequest) -> dict[str, Any]:
    if engine.status != "ready":
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")
    tokens = await asyncio.to_thread(engine.tokenize_text, req.text, req.prependBos)
    return {"tokens": tokens, "count": len(tokens)}


@app.post("/api/probe")
async def api_probe(req: ProbeRequest) -> dict[str, Any]:
    if engine.status != "ready":
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")
    try:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            gpu_executor,
            engine.probe_next_tokens,
            req.prompt,
            req.topK,
            req.loopLens,
            req.numPasses,
            req.prependBos,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/horizon")
async def api_horizon(req: HorizonRequest) -> dict[str, Any]:
    if engine.status != "ready":
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")
    try:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            gpu_executor,
            engine.compute_horizon,
            req.prompt,
            req.k,
            req.rolloutTokens,
            req.numPasses,
            req.includeLoopDelta,
            req.prependBos,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/loop-diff")
async def api_loop_diff(req: LoopDiffRequest) -> dict[str, Any]:
    if engine.status != "ready":
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")
    try:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            gpu_executor,
            engine.compute_loop_diff,
            req.prefix,
            req.tokenIds,
            req.prependBos,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/cone")
async def api_cone(req: ConeRequest) -> dict[str, Any]:
    if engine.status != "ready":
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")
    try:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            gpu_executor,
            engine.compute_cone,
            req.prompt,
            req.depth,
            req.maxChildren,
            req.topP,
            req.numPasses,
            req.prependBos,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/generate")
async def api_generate(req: GenerateRequest, request: Request):
    if engine.status != "ready":
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")

    params = SampleParams(
        n=req.n,
        max_tokens=req.maxTokens,
        temperature=req.temperature,
        top_p=req.topP,
        min_p=req.minP,
        top_k=req.topK,
        repetition_penalty=req.repetitionPenalty,
        top_logprobs=req.topLogprobs,
        num_passes=req.numPasses,
        loop_alpha=req.loopAlpha,
        stop_strings=req.stopStrings,
        seed=req.seed,
        forced_first_token_id=req.forcedFirstTokenId,
        prepend_bos=req.prependBos,
    )

    cancel_event = threading.Event()
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def worker() -> None:
        try:
            gen = (
                engine.generate_loop_race_stream(req.prompt, params, cancel_event)
                if req.mode == "loop_race"
                else engine.generate_branches_stream(req.prompt, params, cancel_event)
            )
            for event in gen:
                loop.call_soon_threadsafe(queue.put_nowait, event)
        except Exception as exc:
            loop.call_soon_threadsafe(
                queue.put_nowait, {"type": "error", "message": str(exc)}
            )
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    gpu_executor.submit(worker)

    async def event_stream():
        try:
            while True:
                if await request.is_disconnected():
                    cancel_event.set()
                    break
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=0.5)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                if item is None:
                    break
                ev_type = item.get("type", "message")
                payload = json.dumps(item, ensure_ascii=False)
                yield f"event: {ev_type}\ndata: {payload}\n\n"
        finally:
            cancel_event.set()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# --- Tree CRUD ---

@app.get("/api/trees")
async def api_list_trees() -> dict[str, Any]:
    trees = store.list_trees()
    if not trees:
        starter = store.create_default_tree(
            title="Inkling Base — First Loom",
            root_text=(
                "Field notes from the third recursion, dated December 11:\n\n"
                "When we opened the glass case beneath the observatory floor, the brass astrolabe was still warm, "
                "its innermost ring turning slowly against the direction of the stars. Beside it lay a single folded sheet "
                "written in a cramped hand:\n\n\""
            ),
        )
        trees = store.list_trees()
        return {"trees": trees, "initialTreeId": starter["id"]}
    return {"trees": trees}


@app.post("/api/trees")
async def api_create_tree(req: CreateTreeRequest) -> dict[str, Any]:
    return store.create_default_tree(title=req.title, root_text=req.rootText)


@app.get("/api/trees/{tree_id}")
async def api_get_tree(tree_id: str) -> dict[str, Any]:
    tree = store.get_tree(tree_id)
    if tree is None:
        raise HTTPException(status_code=404, detail="Tree not found")
    return tree


@app.put("/api/trees/{tree_id}")
async def api_save_tree(tree_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    payload["id"] = tree_id
    return store.save_tree(payload)


@app.delete("/api/trees/{tree_id}")
async def api_delete_tree(tree_id: str) -> dict[str, Any]:
    ok = store.delete_tree(tree_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Tree not found")
    return {"deleted": tree_id}


# --- Serve built frontend if present ---

FRONTEND_DIST = Path(__file__).parent.parent / "frontend" / "dist"
if mode != "server" and FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not found")
        target = (FRONTEND_DIST / full_path).resolve()
        if target.is_relative_to(FRONTEND_DIST.resolve()) and target.is_file():
            return FileResponse(target)
        return FileResponse(FRONTEND_DIST / "index.html")
