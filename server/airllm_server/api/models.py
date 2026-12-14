"""``GET /v1/models``, ``GET /v1/models/{id}`` and ``GET /health``."""

from __future__ import annotations

from fastapi import APIRouter, Request

from ..engine import Engine
from ..errors import model_not_found
from ..platform_support import FAIL, recommended_device, run_checks
from ..schemas import ModelCard, ModelList

router = APIRouter()


@router.get("/v1/models", response_model=ModelList)
async def list_models(http_request: Request) -> ModelList:
    engine: Engine = http_request.app.state.engine
    settings = engine.settings
    return ModelList(data=[
        ModelCard(id=name, root=settings.model if name == settings.public_model_name else name)
        for name in settings.model_aliases
    ])


@router.get("/v1/models/{model_id:path}", response_model=ModelCard)
async def retrieve_model(model_id: str, http_request: Request) -> ModelCard:
    engine: Engine = http_request.app.state.engine
    settings = engine.settings
    if model_id not in settings.model_aliases:
        raise model_not_found(model_id, settings.model_aliases)
    return ModelCard(id=model_id, root=model_id)


@router.get("/health")
async def health(http_request: Request) -> dict:
    """Liveness plus enough state to debug a slow first request.

    ``loaded_model`` is null until a model has actually been loaded, which is the usual
    explanation for a first request that appears to hang: AirLLM is downloading and re-splitting
    the checkpoint into per-layer shards.
    """
    engine: Engine = http_request.app.state.engine
    settings = engine.settings
    return {
        "status": "ok",
        "backend": engine.backend_name,
        "configured_model": settings.model,
        "served_model_name": settings.public_model_name,
        "loaded_model": engine.loaded_model,
        "compression": settings.compression,
        # Configured versus actual: with the CUDA image, AIRLLM_DEVICE is cuda:0 by default, so
        # reporting only the configured value would claim a GPU that may not be present.
        "configured_device": settings.device or "auto",
        "device": engine.effective_device or settings.device or recommended_device(),
        "queue_waiting": engine.queue_waiting,
        "max_queue_size": settings.max_queue_size,
    }


@router.get("/health/platform")
async def platform_report(http_request: Request) -> dict:
    """The ``--doctor`` preflight over HTTP, for debugging a container you cannot shell into."""
    engine: Engine = http_request.app.state.engine
    checks = run_checks(engine.settings)
    return {
        "status": "fail" if any(c.status == FAIL for c in checks) else "ok",
        "checks": [
            {"name": c.name, "status": c.status, "detail": c.detail, "hint": c.hint or None}
            for c in checks
        ],
    }
