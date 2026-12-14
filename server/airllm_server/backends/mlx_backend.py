"""AirLLM backend for Apple silicon (MLX).

``AutoModel.from_pretrained`` returns ``AirLLMLlamaMlx`` on macOS. That class exposes
``model_generate()``, a generator that yields one token id at a time, which this backend drives
directly instead of its ``generate()`` wrapper — the wrapper buffers everything and returns a
finished string, so it cannot stream.

Two upstream limitations are surfaced honestly rather than papered over:

* ``model_generate`` samples with ``sample(logits)`` and never forwards its ``temperature``
  argument, so this path is always greedy. :attr:`supports_sampling` is False and the API layer
  reports that when a request asks for sampling.
* It never stops at EOS, so this backend checks for EOS itself.

It also only implements the Llama family's module layout. For anything else on Apple silicon,
use ``AIRLLM_BACKEND=torch`` (MPS), which lets transformers own the forward pass.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Iterator, List, Optional

from ..errors import internal_error
from .base import Backend, GenerationParams, StreamEvent
from .hf_tokenizer import HFTokenizerMixin

logger = logging.getLogger(__name__)


class MlxAirLLMBackend(HFTokenizerMixin, Backend):
    name = "mlx"

    def __init__(
        self,
        model_path: str,
        *,
        compression: Optional[str] = None,
        layer_shards_saving_path: Optional[str] = None,
        hf_token: Optional[str] = None,
        profiling_mode: bool = False,
        delete_original: bool = False,
        max_context_len: Optional[int] = None,
    ) -> None:
        super().__init__(model_path)
        self._max_context_len = max_context_len

        try:
            import mlx.core as mx  # noqa: F401
            from airllm import AutoModel
        except ImportError as exc:
            raise internal_error(
                f"Could not import the MLX stack ({exc}). The MLX backend needs "
                "`pip install airllm mlx` on Apple silicon."
            ) from exc

        kwargs: Dict[str, Any] = {
            "compression": compression,
            "profiling_mode": profiling_mode,
            "delete_original": delete_original,
        }
        if layer_shards_saving_path:
            kwargs["layer_shards_saving_path"] = layer_shards_saving_path
        if hf_token:
            kwargs["hf_token"] = hf_token

        logger.info("loading %s via AirLLM MLX", model_path)
        self.model = AutoModel.from_pretrained(model_path, **kwargs)
        self.tokenizer = self.model.tokenizer
        logger.info("model ready: %s (context=%d)", model_path, self.context_length)

    @property
    def supports_sampling(self) -> bool:
        return False

    @property
    def context_length(self) -> int:
        if self._max_context_len:
            return self._max_context_len
        return super().context_length

    def stream(self, prompt_token_ids: List[int], params: GenerationParams) -> Iterator[StreamEvent]:
        import mlx.core as mx

        prompt = mx.array([list(prompt_token_ids)])
        eos_ids = set(self.eos_token_ids)

        generated: List[int] = []
        emitted = ""
        finish_reason = "length"

        token_stream = self.model.model_generate(prompt, temperature=params.temperature)
        try:
            for token in token_stream:
                mx.eval(token)
                token_id = int(token.item())

                if token_id in eos_ids:
                    finish_reason = "stop"
                    break

                generated.append(token_id)

                # Re-decode the whole sequence and diff: a single BPE/SentencePiece token can be
                # half a UTF-8 character, so decoding tokens individually would emit mojibake.
                text = self.decode(generated)
                if text.startswith(emitted):
                    delta, emitted = text[len(emitted):], text
                else:
                    # The detokeniser rewrote earlier output (rare, e.g. a leading-space rule);
                    # resync without replaying text the client already has.
                    delta, emitted = "", text

                yield StreamEvent(text=delta, tokens=1)

                if len(generated) >= params.max_new_tokens:
                    finish_reason = "length"
                    break

            yield StreamEvent(text="", tokens=0, finish_reason=finish_reason)
        finally:
            close = getattr(token_stream, "close", None)
            if close is not None:
                close()
