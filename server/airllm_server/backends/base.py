"""Backend interface.

A backend owns exactly one loaded model. It is responsible for tokenisation, chat-template
rendering, and producing text incrementally. Everything generic — stop strings, usage
accounting, OpenAI response shapes, concurrency — lives above it, so adding a backend means
implementing three methods.

Backends are synchronous and blocking on purpose: AirLLM generation is CPU/GPU-bound and the
engine drives them from a worker thread.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence


@dataclass
class GenerationParams:
    """Sampling settings, already normalised from the HTTP request."""

    max_new_tokens: int
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: Optional[int] = None
    min_p: Optional[float] = None
    repetition_penalty: Optional[float] = None
    seed: Optional[int] = None

    @property
    def greedy(self) -> bool:
        return self.temperature <= 0.0


@dataclass
class StreamEvent:
    """One increment of generated text."""

    text: str = ""
    tokens: int = 0
    finish_reason: Optional[str] = None
    """Set on the final event: ``"stop"`` (EOS) or ``"length"`` (hit max_new_tokens)."""


class Backend(abc.ABC):
    """One loaded model, ready to generate."""

    #: short identifier reported in /health and the system fingerprint
    name: str = "base"

    def __init__(self, model_path: str) -> None:
        self.model_path = model_path

    # -- capabilities ---------------------------------------------------------------------

    @property
    def supports_sampling(self) -> bool:
        """Whether temperature/top_p/top_k are actually applied.

        The MLX path ignores them upstream, and quietly pretending otherwise would make
        temperature look broken rather than unimplemented.
        """
        return True

    @property
    @abc.abstractmethod
    def context_length(self) -> int:
        ...

    @property
    def device(self) -> Optional[str]:
        """The device this backend actually runs on, if that is a meaningful notion for it."""
        return None

    @property
    def eos_token_ids(self) -> List[int]:
        return []

    # -- tokenisation ---------------------------------------------------------------------

    @abc.abstractmethod
    def encode(self, text: str) -> List[int]:
        ...

    @abc.abstractmethod
    def decode(self, token_ids: Sequence[int]) -> str:
        ...

    def count_tokens(self, text: str) -> int:
        return len(self.encode(text))

    # -- chat -----------------------------------------------------------------------------

    @abc.abstractmethod
    def render_chat_prompt(
        self,
        messages: List[Dict[str, Any]],
        *,
        template_kwargs: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Turn OpenAI-style messages into the raw prompt string the model expects."""

    # -- generation -----------------------------------------------------------------------

    @abc.abstractmethod
    def stream(self, prompt_token_ids: List[int], params: GenerationParams) -> Iterator[StreamEvent]:
        """Yield text increments for one completion.

        Implementations must stop at EOS or ``max_new_tokens`` and set ``finish_reason`` on the
        last event. Closing the returned generator must abort generation promptly — the engine
        closes it when a stop string matches or the HTTP client disconnects.
        """

    def close(self) -> None:
        """Release model memory. Called when the engine evicts this backend."""


def describe_dtype(value: Any) -> Optional[str]:
    return None if value is None else str(value).replace("torch.", "")
