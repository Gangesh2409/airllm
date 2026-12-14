"""Deterministic in-process backend — no weights, no torch, no GPU.

Exists for two reasons:

* the whole HTTP surface (streaming, usage accounting, stop sequences, errors, ``n``) can be
  tested on any machine, including ones AirLLM cannot run on at all;
* it makes wiring up a client trivial before committing to a multi-gigabyte download.

Enable with ``AIRLLM_BACKEND=mock``. Tunable via ``AIRLLM_MOCK_RESPONSE`` (the text it replies
with) and ``AIRLLM_MOCK_DELAY_MS`` (per-token delay, for exercising streaming and disconnects).
"""

from __future__ import annotations

import os
import re
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence

from .base import Backend, GenerationParams, StreamEvent

_DEFAULT_RESPONSE = (
    "This is the AirLLM mock backend. It streams a canned reply so the OpenAI-compatible "
    "endpoints can be exercised without loading any model weights."
)

# A "token" is a word plus the whitespace that precedes it, so joining tokens reproduces the
# original text byte for byte.
_TOKEN_RE = re.compile(r"\s*\S+|\s+")


def _split(text: str) -> List[str]:
    return _TOKEN_RE.findall(text)


class MockBackend(Backend):
    name = "mock"

    def __init__(
        self,
        model_path: str = "mock-model",
        *,
        response: Optional[str] = None,
        delay_ms: Optional[int] = None,
        context_length: int = 4096,
    ) -> None:
        super().__init__(model_path)
        self._response = response if response is not None else os.environ.get(
            "AIRLLM_MOCK_RESPONSE", _DEFAULT_RESPONSE)
        if delay_ms is None:
            delay_ms = int(os.environ.get("AIRLLM_MOCK_DELAY_MS", "0") or 0)
        self._delay_s = max(0, delay_ms) / 1000.0
        self._context_length = context_length
        self._vocab: Dict[str, int] = {}
        self._inverse: Dict[int, str] = {}

    # -- tokenisation ---------------------------------------------------------------------

    def _token_id(self, token: str) -> int:
        if token not in self._vocab:
            token_id = len(self._vocab) + 1
            self._vocab[token] = token_id
            self._inverse[token_id] = token
        return self._vocab[token]

    def encode(self, text: str) -> List[int]:
        return [self._token_id(token) for token in _split(text)] or [0]

    def decode(self, token_ids: Sequence[int]) -> str:
        return "".join(self._inverse.get(int(i), "") for i in token_ids)

    @property
    def context_length(self) -> int:
        return self._context_length

    # -- chat -----------------------------------------------------------------------------

    def render_chat_prompt(
        self,
        messages: List[Dict[str, Any]],
        *,
        template_kwargs: Optional[Dict[str, Any]] = None,
    ) -> str:
        parts = [f"<|{m['role']}|>\n{m['content']}\n" for m in messages]
        parts.append("<|assistant|>\n")
        return "".join(parts)

    # -- generation -----------------------------------------------------------------------

    def stream(self, prompt_token_ids: List[int], params: GenerationParams) -> Iterator[StreamEvent]:
        tokens = _split(self._response)
        limit = params.max_new_tokens
        # "stop" when the canned reply ends on its own (the EOS analogue), "length" when the
        # request's token budget cuts it off first.
        finish_reason = "length" if len(tokens) > limit else "stop"

        for token in tokens[:limit]:
            if self._delay_s:
                time.sleep(self._delay_s)
            yield StreamEvent(text=token, tokens=1)

        yield StreamEvent(text="", tokens=0, finish_reason=finish_reason)
