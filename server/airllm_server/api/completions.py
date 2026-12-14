"""``POST /v1/completions`` — the legacy text-completion endpoint.

Kept because it is the natural fit for AirLLM: no chat template, just raw text in and out, which
is what base (non-instruct) checkpoints want.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, AsyncIterator, List

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from ..engine import Engine
from ..errors import invalid_request, unsupported
from ..schemas import CompletionChoice, CompletionRequest, CompletionResponse, Usage, _new_id
from .chat import STREAM_HEADERS, _error_event
from .common import (
    SSE_DONE,
    build_params,
    encode_prompt,
    resolve_model,
    validate_sampling_support,
    validate_static,
)

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/v1/completions")
async def create_completion(request: CompletionRequest, http_request: Request):
    engine: Engine = http_request.app.state.engine
    settings = engine.settings

    model_path = resolve_model(settings, request.model)
    # Everything that does not need the model is checked before loading it, so a bad request is
    # never paid for with a multi-gigabyte download.
    validate_static(request, settings)

    if request.logprobs:
        raise unsupported("logprobs", param="logprobs")
    if request.best_of not in (None, 1):
        raise unsupported("best_of", param="best_of")

    try:
        prompts = request.prompt_texts()
    except ValueError as exc:
        raise invalid_request(str(exc), param="prompt") from exc

    if request.stream and len(prompts) > 1:
        raise invalid_request(
            "Streaming supports a single prompt; send one request per prompt.", param="prompt")

    backend = await engine.get_backend(model_path)
    validate_sampling_support(request, backend, settings)

    encoded = [encode_prompt(backend, prompt) for prompt in prompts]
    # One shared token budget: every prompt in a batch must fit the tightest headroom.
    params = build_params(
        request,
        backend,
        settings,
        prompt_tokens=max(len(ids) for ids in encoded),
        requested_max_tokens=request.max_tokens,
    )
    stops = request.stop_sequences()
    model_name = request.model or settings.public_model_name
    fingerprint = engine.system_fingerprint(backend)

    logger.info("completions: model=%s prompts=%d max_new_tokens=%d stream=%s",
                model_path, len(encoded), params.max_new_tokens, request.stream)

    if request.stream:
        stream = _stream_completion(engine, backend, http_request, request, encoded[0], params,
                                    stops, model_name, fingerprint,
                                    _echo_text(request, prompts[0]))
        return StreamingResponse(stream, media_type="text/event-stream", headers=STREAM_HEADERS)

    choices: List[CompletionChoice] = []
    # Each distinct prompt counts once; n repetitions of the same prompt do not, matching OpenAI.
    prompt_tokens = sum(len(ids) for ids in encoded)
    completion_tokens = 0
    index = 0
    for prompt, ids in zip(prompts, encoded):
        for _ in range(request.n):
            result = await engine.complete(backend, ids, params, stops)
            completion_tokens += result.completion_tokens
            choices.append(CompletionChoice(
                index=index,
                text=_echo_text(request, prompt) + result.text,
                finish_reason=result.finish_reason,
            ))
            index += 1

    return CompletionResponse(
        model=model_name,
        choices=choices,
        usage=Usage.of(prompt_tokens, completion_tokens),
        system_fingerprint=fingerprint,
    )


def _echo_text(request: CompletionRequest, prompt: Any) -> str:
    """OpenAI's ``echo`` prefixes the completion with the prompt."""
    if not request.echo:
        return ""
    return prompt if isinstance(prompt, str) else ""


async def _stream_completion(
    engine: Engine,
    backend,
    http_request: Request,
    request: CompletionRequest,
    prompt_token_ids: List[int],
    params,
    stops: List[str],
    model_name: str,
    fingerprint: str,
    echo: str,
) -> AsyncIterator[str]:
    completion_id = _new_id("cmpl")
    created = int(time.time())
    completion_tokens = 0

    def chunk(index: int, text: str, finish_reason=None) -> str:
        payload = CompletionResponse(
            id=completion_id,
            created=created,
            model=model_name,
            system_fingerprint=fingerprint,
            choices=[CompletionChoice(index=index, text=text, finish_reason=finish_reason)],
            usage=Usage(),
        ).model_dump(exclude_none=True)
        # /v1/completions streams the same object shape, minus usage until the very end.
        payload.pop("usage", None)
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    try:
        if echo:
            yield chunk(0, echo)

        for index in range(request.n):
            finish_reason = "stop"
            choice_tokens = 0
            async for event in engine.stream(backend, prompt_token_ids, params, stops):
                if await http_request.is_disconnected():
                    logger.info("client disconnected; aborting generation for %s", completion_id)
                    return
                choice_tokens = event.completion_tokens
                if event.text:
                    yield chunk(index, event.text)
                if event.finish_reason is not None:
                    finish_reason = event.finish_reason
            completion_tokens += choice_tokens
            yield chunk(index, "", finish_reason=finish_reason)

        if request.wants_usage_in_stream():
            payload = CompletionResponse(
                id=completion_id,
                created=created,
                model=model_name,
                system_fingerprint=fingerprint,
                choices=[],
                usage=Usage.of(len(prompt_token_ids), completion_tokens),
            ).model_dump(exclude_none=True)
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

        yield SSE_DONE
    except Exception as exc:
        logger.exception("error while streaming %s", completion_id)
        yield _error_event(exc)
        yield SSE_DONE
