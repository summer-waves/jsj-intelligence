"""
main.py - the web API.

    GET  /health   is the server up, which library and model are loaded
    POST /ask      {"question": "..."} -> a cited, safety-checked answer
    GET  /docs     automatic interactive documentation (try /ask right in the browser)

Start it from the backend folder:   uvicorn app.main:app --reload
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from . import __version__
from .config import Settings
from .events import EventLogger, question_fields, result_fields
from .limits import DailyCap, SlidingWindowLimiter
from .llm.base import LLMError
from .schemas import AskRequest, AskResponse, HealthResponse
from .service import AssistantService, build_service

log = logging.getLogger("jsj")


def visitor_key(request: Request, behind_proxy: bool) -> str:
    """Who is asking. In the cloud the last X-Forwarded-For entry is the address Google saw; earlier entries
    can be written by the visitor, so they are ignored. If that assumption were wrong, visitors would share one
    bucket: the site would be too strict, never too open."""
    if behind_proxy:
        parts = [p.strip() for p in request.headers.get("x-forwarded-for", "").split(",") if p.strip()]
        if parts:
            return parts[-1]
    return request.client.host if request.client else "unknown"


def create_app(service: AssistantService | None = None) -> FastAPI:
    """Build the app. Tests pass a ready-made service; normally the service is built at startup."""
    settings = Settings.from_env()
    visitor_limiter = SlidingWindowLimiter([(settings.rate_per_minute, 60), (settings.rate_per_day, 86400)])
    daily_cap = DailyCap(settings.daily_limit)
    events = EventLogger(settings.event_log, salt=os.environ.get("JSJ_VISITOR_SALT") or None)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service or build_service(settings)
        warm_up = getattr(app.state.service.llm, "warm_up", None)  # only some clients have one (Gemini)
        if callable(warm_up):
            try:
                warm_up()
            except Exception as e:  # a failed warm-up must not stop the server; the first real question will report the problem
                log.warning("model warm-up failed: %s", e)
        yield

    app = FastAPI(title="JSJ Intelligence API", version=__version__, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),  # the website's address(es); set JSJ_CORS_ORIGINS to change
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request):
        svc = request.app.state.service
        return HealthResponse(
            status="ok", library_mode=svc.settings.library_mode, chunks=svc.chunk_count,
            retrieval=svc.retrieval_method, model=svc.llm.name,
        )

    @app.post("/ask", response_model=AskResponse)
    def ask(body: AskRequest, request: Request):
        svc = request.app.state.service
        key = visitor_key(request, settings.behind_proxy)
        base = {"visitor": events.visitor_id(key), **question_fields(body.question)}
        wait = visitor_limiter.check(key)
        if wait is not None:
            events.log(outcome="rate_limited", wait_seconds=wait, **base)
            raise HTTPException(
                status_code=429, headers={"Retry-After": str(wait)},
                detail=f"You are asking questions faster than this demo allows. Please wait about {wait} seconds and try again.")
        if not daily_cap.try_take():
            events.log(outcome="daily_cap", **base)
            raise HTTPException(
                status_code=429, headers={"Retry-After": "3600"},
                detail="This demo has reached its daily question limit. Please come back tomorrow.")
        try:
            result = svc.answer(body.question)
        except LLMError as e:
            log.warning("model call failed: %s", e)
            events.log(outcome="model_error", error_type=type(e).__name__, **base)
            raise HTTPException(status_code=503, detail=str(e))
        log.info("answered refused=%s withheld=%s total_ms=%d", result.refused,
                 result.withheld_reason, result.timings.total_ms)  # the question text itself is not logged
        events.log(**result_fields(result), **base)
        return result

    return app


app = create_app()
