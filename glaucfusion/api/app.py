"""HTTP API and web interface.

python -m glaucfusion.api.app            # http://127.0.0.1:8700
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import socket
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .. import __version__
from .. import config as C
from .report import build
from .store import CaseStore

log = logging.getLogger("glaucfusion")
MAX_BYTES = 40 * 1024 * 1024
SAMPLES = C.ROOT / "samples"
Eye = Literal["OD", "OS", ""]
LOCAL = ("127.0.0.1", "localhost", "testserver")


def create_app(engine=None, db_path: Path | None = None, hosts: tuple[str, ...] = LOCAL) -> FastAPI:
    """``engine`` can be injected, which is how the tests run without weights.

    ``hosts`` are the names the server answers to. Refusing others stops a web page
    from reaching the stored photographs through a domain that points at this computer.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.engine = engine
        if engine is None:
            from ..inference.engine import Engine

            app.state.engine = await run_in_threadpool(Engine)
            await run_in_threadpool(app.state.engine.warm_up)
        app.state.store = CaseStore(db_path or Path(os.environ.get("GLAUCFUSION_DB", C.ROOT / "var" / "cases.sqlite3")))
        yield

    app = FastAPI(title="GlaucFusion", version=__version__, lifespan=lifespan, docs_url="/api/docs", openapi_url="/api/openapi.json")

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(hosts))

    @app.middleware("http")
    async def headers(request: Request, call_next):
        if request.method not in ("GET", "HEAD") and request.headers.get("sec-fetch-site") == "cross-site":
            return JSONResponse({"detail": "Requests from other websites are refused."}, 403)
        r = await call_next(request)
        r.headers["X-Content-Type-Options"] = "nosniff"
        r.headers["Referrer-Policy"] = "no-referrer"
        if not request.url.path.startswith("/api/docs"):
            r.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'"
        if request.url.path.startswith("/api"):
            r.headers["Cache-Control"] = "no-store"
        else:  # revalidate, so an update never mixes old and new interface files
            r.headers["Cache-Control"] = "no-cache"
        return r

    @app.exception_handler(Exception)
    async def unexpected(_request: Request, exc: Exception):
        log.exception("request failed", exc_info=exc)
        return JSONResponse({"detail": "The analysis failed. The server log has the details."}, 500)

    async def analyse(data: bytes, label: str, eye: str, prevalence: float, extra: dict | None = None) -> dict:
        from ..inference.engine import ImageRejected

        try:
            result = await run_in_threadpool(app.state.engine.analyse, data, eye or None, prevalence)
        except ImageRejected as e:
            raise HTTPException(422, str(e)) from e
        return app.state.store.add(label, result | (extra or {}))

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ready", **app.state.engine.info()}

    @app.post("/api/analyses", status_code=201)
    async def create(
        file: UploadFile = File(...), eye: Eye = Form(""), label: str = Form("", max_length=80), prevalence: float = Form(0.5, gt=0, lt=1)
    ) -> dict:
        data = await file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "This file is larger than 40 MB. Export it at a smaller size.")
        if not data:
            raise HTTPException(422, "This file is empty.")
        return await analyse(data, label.strip() or Path(file.filename or "Untitled").name[:80], eye, prevalence)

    @app.get("/api/analyses")
    def cases(limit: int = Query(200, ge=1, le=1000)) -> list[dict]:
        return app.state.store.list(limit)

    def _case(case_id: str) -> dict:
        case = app.state.store.get(case_id)
        if case is None:
            raise HTTPException(404, "This case does not exist. It may have been deleted.")
        return case

    @app.get("/api/analyses/{case_id}")
    def one(case_id: str) -> dict:
        return _case(case_id)

    @app.delete("/api/analyses/{case_id}", status_code=204)
    def remove(case_id: str) -> Response:
        if not app.state.store.delete(case_id):
            raise HTTPException(404, "This case does not exist. It may have been deleted.")
        return Response(status_code=204)

    @app.get("/api/analyses/{case_id}/report.pdf")
    def pdf(case_id: str) -> Response:
        name = f"glaucfusion-{case_id}.pdf"
        return Response(build(_case(case_id)), media_type="application/pdf", headers={"Content-Disposition": f'inline; filename="{name}"'})

    def _samples() -> list[dict]:
        f = SAMPLES / "samples.json"
        return json.loads(f.read_text()) if f.exists() else []

    @app.get("/api/samples")
    def samples() -> list[dict]:
        """Held-out photographs. The diagnosis is only sent with the analysis."""
        return [{k: s[k] for k in ("id", "source", "eye")} | {"thumb": f"/samples/{s['id']}.jpg"} for s in _samples()]

    @app.post("/api/samples/{sample_id}/analyses", status_code=201)
    async def analyse_sample(sample_id: str, prevalence: float = Form(0.5, gt=0, lt=1)) -> dict:
        s = next((s for s in _samples() if s["id"] == sample_id), None)
        if s is None:
            raise HTTPException(404, "This sample does not exist.")
        return await analyse((SAMPLES / s["file"]).read_bytes(), s["title"], s["eye"] or "", prevalence, {"truth": s["truth"]})

    @app.get("/api/evidence")
    def evidence() -> dict:
        out = {}
        for k in ("evaluation", "segmentation", "dataset", "leakage", "original_unet", "quality", "explanations"):
            f = C.METRIC_DIR / f"{k}.json"
            out[k] = json.loads(f.read_text()) if f.exists() else None
        return out

    if (SAMPLES / "thumbs").exists():
        app.mount("/samples", StaticFiles(directory=SAMPLES / "thumbs"), name="samples")
    app.mount("/static", StaticFiles(directory=C.WEB_DIR / "static", check_dir=False), name="static")

    @app.get("/{path:path}", include_in_schema=False)
    def page(path: str) -> FileResponse:
        if path.startswith("api/"):
            raise HTTPException(404, "Unknown API address")
        return FileResponse(C.WEB_DIR / "index.html")

    return app


def _open_when_ready(url: str) -> None:
    import urllib.request
    import webbrowser

    for _ in range(240):
        try:
            with urllib.request.urlopen(url + "/api/health", timeout=2):
                webbrowser.open(url)
                return
        except OSError:
            time.sleep(0.5)


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8700)
    ap.add_argument("--open", action="store_true", help="open the browser once the models are loaded")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    missing = [n for n in ("seg_locate.pt", "seg_roi.pt", "calibration.json", "quality.json") if not (C.MODEL_DIR / n).exists()]
    if missing:
        raise SystemExit(f"Trained files are missing from {C.MODEL_DIR}: {', '.join(missing)}. See README.md.")
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", a.port)) == 0:
            raise SystemExit(
                f"Port {a.port} is already in use. GlaucFusion may be running: open http://127.0.0.1:{a.port}, or choose another --port."
            )
    if a.open:
        threading.Thread(target=_open_when_ready, args=(f"http://127.0.0.1:{a.port}",), daemon=True).start()
    hosts = LOCAL if a.host in LOCAL else ("*",)
    uvicorn.run(create_app(hosts=hosts), host=a.host, port=a.port)


if __name__ == "__main__":
    main()
