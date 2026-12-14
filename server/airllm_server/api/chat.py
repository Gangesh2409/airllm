"""``POST /v1/chat/completions``."""

from __future__ import annotations

import json
import logging
import time
from typing import AsyncIterator, List

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from ..chat import normalize_messages
from ..engine import Engine
from ..schemas import (
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChoiceDelta,
    ResponseMessage,
    Usage,
    _new_id,
)
from .common import (
    SSE_DONE,
    build_params,
    resolve_model,
    sse,
    validate_chat_static,
    validate_sampling_support,
)

logger = logging.getLogger(__name__)

router = APIRouter()

STREAM_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    # Stops nginx and friends from buffering the stream into one lump.
    "X-Accel-Buffering": "no",
}


@router.post("/v1/chat/completions")
async def create_chat_completion(request: ChatCompletionRequest, http_request: Request):
    engine: Engine = http_request.app.state.engine
    settings = engine.settings

    model_path = resolve_model(settings, request.model)
    # Validate everything that does not need the model first, so a malformed request cannot
    # trigger a multi-gigabyte download and layer-split before being rejected.
    validate_chat_static(request, settings)
    messages = normalize_messages(request.messages)

    # Load before deciding how to respond: a load failure must be able to set the HTTP status,
    # which is impossible once a streaming response has started.
    backend = await engine.get_backend(model_path)
    validate_sampling_support(request, backend, settings)

    prompt = backend.render_chat_prompt(messages, template_kwargs=request.chat_template_kwargs)
    prompt_token_ids = backend.encode(prompt)

    params = build_params(
        request,
        backend,
        settings,
        prompt_tokens=len(prompt_token_ids),
        requested_max_tokens=request.effective_max_tokens(),
    )
    stops = request.stop_sequences()
    model_name = request.model or settings.public_model_name
    fingerprint = engine.system_fingerprint(backend)

    logger.info("chat: model=%s prompt_tokens=%d max_new_tokens=%d n=%d stream=%s",
                model_path, len(prompt_token_ids), params.max_new_tokens, request.n, request.stream)

    if request.stream:
        stream = _stream_chat(engine, backend, http_request, request, prompt_token_ids, params,
                              stops, model_name, fingerprint, len(prompt_token_ids))
        return StreamingResponse(stream, media_type="text/event-stream", headers=STREAM_HEADERS)

    choices: List[ChatCompletionChoice] = []
    completion_tokens = 0
    for index in range(request.n):
        result = await engine.complete(backend, prompt_token_ids, params, stops)
        completion_tokens += result.completion_tokens
        choices.append(ChatCompletionChoice(
            index=index,
            message=ResponseMessage(content=result.text),
            finish_reason=result.finish_reason,
        ))

    return ChatCompletionResponse(
        model=model_name,
        choices=choices,
        # prompt_tokens counts the prompt once regardless of n, as OpenAI reports it.
        usage=Usage.of(len(prompt_token_ids), completion_tokens),
        system_fingerprint=fingerprint,
    )


async def _stream_chat(
    engine: Engine,
    backend,
    http_request: Request,
    request: ChatCompletionRequest,
    prompt_token_ids: List[int],
    params,
    stops: List[str],
    model_name: str,
    fingerprint: str,
    prompt_tokens: int,
) -> AsyncIterator[str]:
    completion_id = _new_id("chatcmpl")
    created = int(time.time())
    completion_tokens = 0

    def chunk(index: int, delta: ChoiceDelta, finish_reason=None) -> str:
        return sse(ChatCompletionChunk(
            id=completion_id,
            created=created,
            model=model_name,
            system_fingerprint=fingerprint,
            choices=[ChatCompletionChunkChoice(index=index, delta=delta,
                                               finish_reason=finish_reason)],
        ))

    try:
        # n > 1 streams sequentially: choice 0 completes, then choice 1 starts. AirLLM is
        # single-flight anyway, so interleaving would buy nothing.
        for index in range(request.n):
            yield chunk(index, ChoiceDelta(role="assistant", content=""))

            finish_reason = "stop"
            # EngineEvent.completion_tokens is cumulative within one completion, so take the
            # last value and add it to the total once this choice is done.
            choice_tokens = 0
            async for event in engine.stream(backend, prompt_token_ids, params, stops):
                if await http_request.is_disconnected():
                    logger.info("client disconnected; aborting generation for %s", completion_id)
                    return
                choice_tokens = event.completion_tokens
                if event.text:
                    yield chunk(index, ChoiceDelta(content=event.text))
                if event.finish_reason is not None:
                    finish_reason = event.finish_reason

            completion_tokens += choice_tokens
            yield chunk(index, ChoiceDelta(), finish_reason=finish_reason)

        if request.wants_usage_in_stream():
            # OpenAI's include_usage adds a final chunk with an empty choices array.
            yield sse(ChatCompletionChunk(
                id=completion_id,
                created=created,
                model=model_name,
                system_fingerprint=fingerprint,
                choices=[],
                usage=Usage.of(prompt_tokens, completion_tokens),
            ))

        yield SSE_DONE
    except Exception as exc:
        # Headers are already sent, so the status code cannot change. Emit an error event (the
        # convention other OpenAI-compatible servers use) and close the stream cleanly.
        logger.exception("error while streaming %s", completion_id)
        yield _error_event(exc)
        yield SSE_DONE


def _error_event(exc: Exception) -> str:
    from ..errors import APIError

    if isinstance(exc, APIError):
        payload = exc.to_dict()
    else:
        payload = {"error": {"message": f"{type(exc).__name__}: {exc}",
                             "type": "server_error", "param": None, "code": "internal_error"}}
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
