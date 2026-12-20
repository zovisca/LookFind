"""LookFind API.

    GET  /api/health   is a model loaded, which one, on which device
    POST /api/ground   multipart: file (image) + query (text) -> the region that matches the description

Run:  uvicorn app.main:app --app-dir backend --port 8000
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from . import query as q
from .boxes import Candidate, scale
from .config import Settings
from .grounding import Grounder, load_grounder
from .imagecheck import ImageCheckError, prepare
from .postprocess import filter_contrastive, select
from .schemas import BoxOut, CandidateOut, GroundResponse, Health

log = logging.getLogger("lookfind")

MESSAGES = {
    "found": "Found the item that matches your description.",
    "ambiguous": "More than one item matches. Add a detail (pattern, length, position) to pick one.",
    "not_found": "No item matches your description confidently. Try different words.",
}


class ApiError(HTTPException):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(status_code=status, detail={"code": code, "message": message})


def _out(c: Candidate, factor: float) -> CandidateOut:
    x1, y1, x2, y2 = scale(c.box, factor)
    return CandidateOut(box=BoxOut(x1=x1, y1=y1, x2=x2, y2=y2), score=round(c.score, 4), label=c.label)


def create_app(settings: Settings | None = None, grounder: Grounder | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.grounder, app.state.model_error = grounder, None
        if grounder is None:
            try:
                app.state.grounder = load_grounder(
                    settings.model_name, settings.model_id, settings.device,
                    settings.box_threshold, settings.text_threshold,
                )
                log.info("Loaded %s on %s", app.state.grounder.model_id, app.state.grounder.device)
            except Exception as exc:  # keep the server up so /api/health can explain the problem
                log.exception("Model failed to load")
                app.state.model_error = f"{type(exc).__name__}: {exc}"
        yield

    app = FastAPI(title="LookFind API", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware, allow_origins=list(settings.frontend_origins), allow_methods=["GET", "POST"], allow_headers=["*"]
    )

    @app.exception_handler(HTTPException)
    async def http_error(_: Request, exc: HTTPException):
        detail = exc.detail if isinstance(exc.detail, dict) else {"code": "error", "message": str(exc.detail)}
        return JSONResponse(status_code=exc.status_code, content={"detail": detail})

    @app.get("/api/health", response_model=Health)
    def health(request: Request) -> Health:
        g = request.app.state.grounder
        return Health(
            status="ok" if g else "model_unavailable",
            model=g.name if g else None,
            model_id=g.model_id if g else None,
            device=g.device if g else None,
            prompt_template=settings.prompt_template,
            contrastive=bool(g) and settings.contrastive and g.name == "grounding-dino",
            error=request.app.state.model_error,
        )

    @app.post("/api/ground", response_model=GroundResponse)
    def ground(request: Request, file: UploadFile = File(...), query: str = Form("")) -> GroundResponse:
        g: Grounder | None = request.app.state.grounder
        if g is None:
            raise ApiError(503, "model_unavailable", request.app.state.model_error or "The model is not loaded.")

        try:
            text = q.validate(query)
        except q.QueryError as exc:
            raise ApiError(422, exc.code, exc.message)

        limit = int(settings.max_upload_mb * 1024 * 1024)
        data = file.file.read(limit + 1)
        if len(data) > limit:
            raise ApiError(413, "file_too_large", f"The file is too large. The limit is {settings.max_upload_mb:g} MB.")
        try:
            prepared = prepare(data, settings.min_side, settings.max_side)
        except ImageCheckError as exc:
            raise ApiError(exc.status, exc.code, exc.message)

        use_contrastive = settings.contrastive and g.name == "grounding-dino"
        if use_contrastive:
            prompt, query_words, distractors = q.build_contrastive_prompt(text, settings.prompt_template)
        else:
            prompt, query_words, distractors = q.build_prompt(text, settings.prompt_template), [], []
        start = time.perf_counter()
        try:
            candidates = g.predict(prepared.image, prompt)
        except Exception:
            log.exception("Inference failed")
            raise ApiError(500, "inference_failed", "The model could not process this image. Try another photo.")
        ms = (time.perf_counter() - start) * 1000
        if use_contrastive:
            candidates = filter_contrastive(candidates, query_words, distractors)

        w, h = prepared.image.size
        sel = select(candidates, w, h, settings.accept_threshold, settings.ambiguity_margin, settings.ambiguity_iou)
        f = prepared.scale_back
        ow, oh = prepared.original_size
        return GroundResponse(
            status=sel.status,
            message=MESSAGES[sel.status],
            query=text,
            prompt=prompt,
            best=_out(sel.best, f) if sel.best else None,
            alternatives=[_out(c, f) for c in sel.alternatives],
            image_width=ow,
            image_height=oh,
            inference_ms=round(ms, 1),
            model=g.model_id,
            accept_threshold=settings.accept_threshold,
        )

    # Serve the built React app (npm run build) from the same server, if it exists.
    if settings.frontend_dist.is_dir():
        app.mount("/", StaticFiles(directory=settings.frontend_dist, html=True), name="frontend")

    return app


app = create_app()
