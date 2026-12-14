"""Generation engine: model lifecycle, admission control, and stop-sequence handling.

Two facts about AirLLM drive this design:

1. Loading a model is expensive (it downloads the checkpoint and re-splits it into per-layer
   shards on first use), so a loaded model is cached and only evicted when a different one is
   requested.
2. Generation streams every layer's weights from disk for every token. Two concurrent
   generations double the disk traffic and the peak VRAM while making both slower, which
   defeats the point of AirLLM. So generation is strictly single-flight: requests queue for one
   slot, and past a configured queue depth the server sheds load with a 503.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
from dataclasses import dataclass
from typing import AsyncIterator, Iterable, Iterator, List, Optional

from .backends import Backend, GenerationParams, build_backend, resolve_backend_name
from .config import Settings
from .errors import APIError, internal_error, server_overloaded
from .stopping import StopSequenceFilter

logger = logging.getLogger(__name__)


@dataclass
class EngineEvent:
    """One increment of client-visible output."""

    text: str = ""
    completion_tokens: int = 0
    """Cumulative tokens generated so far, so usage stays correct if the client disconnects."""
    finish_reason: Optional[str] = None


class Engine:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._backend: Optional[Backend] = None
        self._backend_path: Optional[str] = None
        self._load_lock: Optional[asyncio.Lock] = None
        self._slot: Optional[asyncio.Semaphore] = None
        self._waiting = 0

    # -- lifecycle ------------------------------------------------------------------------

    async def start(self) -> None:
        # Built here rather than in __init__ so they bind to the running loop.
        self._load_lock = asyncio.Lock()
        self._slot = asyncio.Semaphore(1)
        if self.settings.preload:
            await self.get_backend(self.settings.model)

    async def shutdown(self) -> None:
        backend, self._backend, self._backend_path = self._backend, None, None
        if backend is not None:
            await asyncio.to_thread(backend.close)

    @property
    def loaded_model(self) -> Optional[str]:
        return self._backend_path

    @property
    def queue_waiting(self) -> int:
        """Requests currently waiting for the generation slot."""
        return self._waiting

    @property
    def effective_device(self) -> Optional[str]:
        """The device the loaded backend actually runs on, or None if nothing is loaded."""
        return self._backend.device if self._backend is not None else None

    @property
    def backend_name(self) -> str:
        if self._backend is not None:
            return self._backend.name
        try:
            return resolve_backend_name(self.settings)
        except APIError:
            return "unavailable"

    def system_fingerprint(self, backend: Backend) -> str:
        """Stable identifier for the (backend, model, quantization) triple, as OpenAI does."""
        raw = f"{backend.name}:{backend.model_path}:{self.settings.compression or 'none'}"
        return "fp_" + hashlib.sha256(raw.encode()).hexdigest()[:12]

    # -- model loading --------------------------------------------------------------------

    async def get_backend(self, model_path: str) -> Backend:
        """Return a backend for ``model_path``, loading (and evicting) as needed."""
        if self._backend is not None and self._backend_path == model_path:
            return self._backend

        assert self._load_lock is not None, "Engine.start() was not awaited"
        async with self._load_lock:
            if self._backend is not None and self._backend_path == model_path:
                return self._backend

            if self._backend is not None:
                # Only one model fits in memory at a time; swapping is expensive but explicit.
                logger.info("evicting %s to load %s", self._backend_path, model_path)
                old, self._backend, self._backend_path = self._backend, None, None
                await asyncio.to_thread(old.close)

            try:
                backend = await asyncio.to_thread(build_backend, model_path, self.settings)
            except APIError:
                raise
            except Exception as exc:  # noqa: BLE001 - turn loader failures into a clean 500
                logger.exception("failed to load %s", model_path)
                raise internal_error(f"Failed to load model {model_path!r}: {exc}") from exc

            self._backend, self._backend_path = backend, model_path
            return backend

    # -- admission control ----------------------------------------------------------------

    @contextlib.asynccontextmanager
    async def generation_slot(self) -> AsyncIterator[None]:
        assert self._slot is not None, "Engine.start() was not awaited"
        if self._waiting >= self.settings.max_queue_size:
            raise server_overloaded(self._waiting)
        self._waiting += 1
        try:
            await self._slot.acquire()
        finally:
            self._waiting -= 1
        try:
            yield
        finally:
            self._slot.release()

    # -- generation -----------------------------------------------------------------------

    async def stream(
        self,
        backend: Backend,
        prompt_token_ids: List[int],
        params: GenerationParams,
        stops: Iterable[str],
    ) -> AsyncIterator[EngineEvent]:
        """Stream one completion, applying stop sequences and counting tokens.

        Holds the single generation slot for the whole stream, so the caller should start
        consuming promptly.
        """
        stop_filter = StopSequenceFilter(stops)
        produced = 0

        async with self.generation_slot():
            async for event in _aiter(backend.stream(prompt_token_ids, params)):
                produced += event.tokens

                if event.text:
                    visible = stop_filter.push(event.text)
                    if visible:
                        yield EngineEvent(text=visible, completion_tokens=produced)
                    if stop_filter.triggered:
                        # Returning closes backend.stream(), which aborts generation.
                        yield EngineEvent(completion_tokens=produced, finish_reason="stop")
                        return

                if event.finish_reason is not None:
                    tail = stop_filter.flush()
                    if tail:
                        yield EngineEvent(text=tail, completion_tokens=produced)
                    yield EngineEvent(completion_tokens=produced,
                                      finish_reason=event.finish_reason)
                    return

        # The backend ended without declaring a reason; treat as a natural stop.
        yield EngineEvent(completion_tokens=produced, finish_reason="stop")

    async def complete(
        self,
        backend: Backend,
        prompt_token_ids: List[int],
        params: GenerationParams,
        stops: Iterable[str],
    ) -> "Completion":
        """Run one completion to the end and return it whole."""
        parts: List[str] = []
        tokens = 0
        finish_reason = "stop"
        async for event in self.stream(backend, prompt_token_ids, params, stops):
            if event.text:
                parts.append(event.text)
            tokens = event.completion_tokens
            if event.finish_reason is not None:
                finish_reason = event.finish_reason
        return Completion(text="".join(parts), completion_tokens=tokens,
                          finish_reason=finish_reason)


@dataclass
class Completion:
    text: str
    completion_tokens: int
    finish_reason: str


async def _aiter(sync_iter: Iterator) -> AsyncIterator:
    """Drive a blocking iterator from the event loop, one ``next()`` per worker-thread hop.

    The per-item thread hop is irrelevant next to AirLLM's per-token cost (streaming every
    layer from disk), and it keeps the loop free to serve other requests and to notice
    disconnects.
    """
    iterator = iter(sync_iter)
    sentinel = object()

    def step():
        try:
            return next(iterator)
        except StopIteration:
            return sentinel

    try:
        while True:
            item = await asyncio.to_thread(step)
            if item is sentinel:
                return
            yield item
    finally:
        close = getattr(iterator, "close", None)
        if close is not None:
            # close() raises GeneratorExit inside the backend, which sets its abort flag and
            # joins the generation thread. Do it in a worker thread so a slow abort never blocks
            # the loop, and shield it so a cancelled request (disconnect) still triggers the
            # abort. On the cancellation path the await returns before the join finishes, so a
            # queued request can overlap the tail of the aborted one by at most one token.
            with contextlib.suppress(BaseException):
                await asyncio.shield(asyncio.to_thread(close))
