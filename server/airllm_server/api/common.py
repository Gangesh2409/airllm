"""Shared request validation, parameter normalisation and SSE helpers."""

from __future__ import annotations

import json
import logging
from typing import Any, Iterable, List, Optional

from pydantic import BaseModel

from ..backends import Backend, GenerationParams
from ..config import Settings
from ..errors import context_length_exceeded, invalid_request, model_not_found, unsupported
from ..schemas import ChatCompletionRequest, _SamplingRequest

logger = logging.getLogger(__name__)

SSE_DONE = "data: [DONE]\n\n"


def sse(payload: BaseModel) -> str:
    """Serialise one Server-Sent Event.

    ``exclude_none`` keeps chunks close to what OpenAI puts on the wire, which matters for
    clients that treat the presence of a key as meaningful.
    """
    body = payload.model_dump(exclude_none=True)
    return f"data: {json.dumps(body, ensure_ascii=False)}\n\n"


def resolve_model(settings: Settings, requested: Optional[str]) -> str:
    try:
        return settings.resolve_model(requested)
    except KeyError:
        raise model_not_found(requested or "", settings.model_aliases) from None


def _reject_or_warn(settings: Settings, error_factory) -> None:
    """Fail on a parameter we cannot honour, unless the operator opted into lenient mode."""
    error = error_factory()
    if settings.strict_params:
        raise error
    logger.warning("ignoring unsupported parameter: %s", error.message)


def validate_static(request: _SamplingRequest, settings: Settings) -> None:
    """Checks that need no loaded model.

    Called before the model is loaded: a bad request must not first trigger a multi-gigabyte
    download and layer-split.
    """
    if request.presence_penalty:
        _reject_or_warn(settings, lambda: unsupported(
            "presence_penalty", param="presence_penalty",
            hint="transformers has no equivalent; use the 'repetition_penalty' extension instead."))
    if request.frequency_penalty:
        _reject_or_warn(settings, lambda: unsupported(
            "frequency_penalty", param="frequency_penalty",
            hint="transformers has no equivalent; use the 'repetition_penalty' extension instead."))
    if request.logit_bias:
        _reject_or_warn(settings, lambda: unsupported("logit_bias", param="logit_bias"))


def validate_sampling_support(request: _SamplingRequest, backend: Backend,
                             settings: Settings) -> None:
    """Reject sampling requests that the loaded backend cannot honour (MLX is greedy-only)."""
    if backend.supports_sampling:
        return
    asked_to_sample = (
        (request.temperature is not None and request.temperature > 0)
        or (request.top_p is not None and request.top_p < 1.0)
        or request.top_k is not None
        or request.min_p is not None
    )
    if asked_to_sample:
        _reject_or_warn(settings, lambda: unsupported(
            "Sampling (temperature/top_p/top_k)", param="temperature",
            hint=f"The {backend.name!r} backend always decodes greedily. Use "
                 "AIRLLM_BACKEND=torch for sampling, or send temperature=0."))


def validate_chat_static(request: ChatCompletionRequest, settings: Settings) -> None:
    validate_static(request, settings)

    if request.tools or request.functions or (
        request.tool_choice not in (None, "none", "auto")
    ):
        raise unsupported(
            "Tool/function calling", param="tools",
            hint="AirLLM serves raw completions; this server does not parse tool calls.")
    if request.logprobs or request.top_logprobs:
        raise unsupported("logprobs", param="logprobs")

    response_format = request.response_format or {}
    fmt = response_format.get("type") if isinstance(response_format, dict) else None
    if fmt and fmt != "text":
        raise unsupported(
            f"response_format={fmt!r}", param="response_format",
            hint="Constrained decoding is not implemented, so JSON output cannot be guaranteed.")


def build_params(
    request: _SamplingRequest,
    backend: Backend,
    settings: Settings,
    *,
    prompt_tokens: int,
    requested_max_tokens: Optional[int],
) -> GenerationParams:
    """Turn a validated request into backend sampling parameters.

    Also enforces the context window the way OpenAI does: a request whose prompt plus
    requested completion exceeds it is rejected rather than silently truncated.
    """
    context_len = backend.context_length
    headroom = context_len - prompt_tokens

    if headroom <= 0:
        raise context_length_exceeded(prompt_tokens, requested_max_tokens or 1, context_len)

    if requested_max_tokens is None:
        max_new_tokens = min(settings.default_max_tokens, headroom)
    else:
        if requested_max_tokens > headroom:
            raise context_length_exceeded(prompt_tokens, requested_max_tokens, context_len)
        max_new_tokens = requested_max_tokens

    if settings.max_max_tokens:
        max_new_tokens = min(max_new_tokens, settings.max_max_tokens)

    if max_new_tokens <= 0:
        raise invalid_request(
            f"No room left for a completion: the prompt already uses {prompt_tokens} of "
            f"{context_len} tokens.", param="messages", code="context_length_exceeded")

    temperature = settings.default_temperature if request.temperature is None else request.temperature
    if not backend.supports_sampling:
        temperature = 0.0

    return GenerationParams(
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=1.0 if request.top_p is None else request.top_p,
        top_k=request.top_k,
        min_p=request.min_p,
        repetition_penalty=request.repetition_penalty,
        seed=request.seed,
    )


def encode_prompt(backend: Backend, prompt: Any) -> List[int]:
    """Accept either raw text or a pre-tokenised prompt, as /v1/completions allows."""
    if isinstance(prompt, str):
        return backend.encode(prompt)
    if isinstance(prompt, list):
        return [int(token) for token in prompt]
    raise invalid_request("'prompt' must be a string or an array of token ids.", param="prompt")


def dedupe(values: Iterable[str]) -> List[str]:
    seen: List[str] = []
    for value in values:
        if value and value not in seen:
            seen.append(value)
    return seen
