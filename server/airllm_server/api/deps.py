"""Optional bearer-token auth, matching how OpenAI clients send credentials."""

from __future__ import annotations

from fastapi import Request

from ..errors import APIError

_PUBLIC_PATHS = {"/health", "/health/platform", "/docs", "/redoc", "/openapi.json"}


async def enforce_api_key(request: Request) -> None:
    """Router dependency: require ``Authorization: Bearer <key>`` when keys are configured."""
    settings = request.app.state.engine.settings
    if not settings.api_keys:
        return
    if request.url.path in _PUBLIC_PATHS:
        return

    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or token.strip() not in settings.api_keys:
        raise APIError(
            "Incorrect API key provided. You can pass it as the 'Authorization: Bearer <key>' "
            "header, and configure accepted keys with AIRLLM_API_KEY.",
            status_code=401,
            err_type="invalid_request_error",
            code="invalid_api_key",
        )
