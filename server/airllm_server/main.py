"""FastAPI application factory."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .api import chat, completions, models
from .api.deps import enforce_api_key
from .config import Settings, get_settings
from .engine import Engine
from .errors import APIError

logger = logging.getLogger(__name__)


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = Engine(settings)
        app.state.engine = engine
        await engine.start()
        logger.info("serving %s on %s:%d (backend=%s)", settings.public_model_name,
                    settings.host, settings.port, engine.backend_name)
        try:
            yield
        finally:
            await engine.shutdown()

    app = FastAPI(
        title="AirLLM OpenAI-compatible server",
        description=(
            "OpenAI-compatible chat/completions API served by AirLLM layer-streaming "
            "inference, so large models run on small GPUs and on Apple silicon."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(APIError)
    async def handle_api_error(_: Request, exc: APIError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        # Re-shape FastAPI's 422 into OpenAI's error envelope so clients can parse it.
        first = exc.errors()[0] if exc.errors() else {}
        location = [str(part) for part in first.get("loc", []) if part != "body"]
        return JSONResponse(
            status_code=400,
            content=APIError(
                first.get("msg", "Invalid request."),
                status_code=400,
                param=".".join(location) or None,
            ).to_dict(),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled error")
        return JSONResponse(
            status_code=500,
            content=APIError(f"{type(exc).__name__}: {exc}", status_code=500,
                             err_type="server_error", code="internal_error").to_dict(),
        )

    guard = [Depends(enforce_api_key)]
    app.include_router(models.router, dependencies=guard)
    app.include_router(chat.router, dependencies=guard)
    app.include_router(completions.router, dependencies=guard)

    return app


app = create_app()
