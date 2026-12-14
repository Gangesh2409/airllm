"""AirLLM layer-streaming backend on top of torch + transformers.

This is the path that runs a 70B model on a 4GB card: AirLLM keeps the transformers model on
the ``meta`` device and streams one layer's weights onto the GPU at a time. From this file's
point of view it is an ordinary ``generate()``-capable model, so real token streaming via
``TextIteratorStreamer`` works unchanged.

Works on CUDA, CPU, and Apple-silicon MPS.
"""

from __future__ import annotations

import logging
import sys
import threading
from typing import Any, Dict, Iterator, List, Optional

from ..errors import internal_error
from ..platform_support import recommended_device, recommended_dtype
from .base import Backend, GenerationParams, StreamEvent
from .hf_tokenizer import HFTokenizerMixin

logger = logging.getLogger(__name__)

# How long to wait for the generation thread to notice an abort before giving up on it.
_THREAD_JOIN_TIMEOUT_S = 30.0


def _resolve_device(requested: Optional[str]) -> str:
    return requested or recommended_device()


def _resolve_dtype(requested: Optional[str], device: str):
    """Pick the runtime dtype, or None to keep the checkpoint's own.

    Defaults come from :mod:`platform_support`, which knows the per-device constraints (no fp16
    matmul on CPU, no bf16 on MPS before macOS 14).
    """
    import torch

    name = requested or recommended_dtype(device)
    if name is None:
        return None
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise internal_error(
            f"{name!r} is not a valid torch dtype. Try float32, float16 or bfloat16.")
    if not requested:
        logger.info("using dtype %s for device %s (platform default)", name, device)
    return dtype


class TorchAirLLMBackend(HFTokenizerMixin, Backend):
    name = "torch"

    def __init__(
        self,
        model_path: str,
        *,
        device: Optional[str] = None,
        dtype: Optional[str] = None,
        compression: Optional[str] = None,
        layer_shards_saving_path: Optional[str] = None,
        hf_token: Optional[str] = None,
        prefetching: bool = True,
        profiling_mode: bool = False,
        delete_original: bool = False,
        max_context_len: Optional[int] = None,
    ) -> None:
        super().__init__(model_path)
        import torch  # noqa: F401  (fail here with a clear message if torch is missing)

        self._device = _resolve_device(device)
        self.torch_dtype = _resolve_dtype(dtype, self._device)
        self._max_context_len = max_context_len

        kwargs: Dict[str, Any] = {
            "device": self._device,
            "compression": compression,
            "prefetching": prefetching,
            "profiling_mode": profiling_mode,
            "delete_original": delete_original,
        }
        if self.torch_dtype is not None:
            kwargs["dtype"] = self.torch_dtype
        if layer_shards_saving_path:
            kwargs["layer_shards_saving_path"] = layer_shards_saving_path
        if hf_token:
            kwargs["hf_token"] = hf_token

        logger.info("loading %s via AirLLM (device=%s, compression=%s)", model_path,
                    self._device, compression or "none")
        self.model = self._load(model_path, kwargs)
        self.tokenizer = self.model.tokenizer
        logger.info("model ready: %s (context=%d)", model_path, self.context_length)

    @staticmethod
    def _load(model_path: str, kwargs: Dict[str, Any]):
        """Instantiate the AirLLM streaming model.

        On macOS ``AutoModel.from_pretrained`` unconditionally returns the MLX implementation,
        so this backend reaches for ``AirLLMBaseModel`` directly there. Everywhere else
        AutoModel is preferable: it maps custom architectures (ChatGLM, Baichuan, Kimi K3, ...)
        onto their dedicated subclasses.
        """
        try:
            if sys.platform == "darwin":
                from airllm.airllm_base import AirLLMBaseModel

                return AirLLMBaseModel(model_path, **kwargs)
            from airllm import AutoModel

            return AutoModel.from_pretrained(model_path, **kwargs)
        except ImportError as exc:
            raise internal_error(
                f"Could not import airllm ({exc}). Install it with `pip install airllm`. "
                "On macOS the airllm package also imports mlx at import time, so Apple silicon "
                "needs `pip install mlx`; on an Intel Mac neither AirLLM backend can run."
            ) from exc

    @property
    def device(self) -> str:
        return self._device

    @property
    def context_length(self) -> int:
        if self._max_context_len:
            return self._max_context_len
        return super().context_length

    # -- generation -----------------------------------------------------------------------

    def stream(self, prompt_token_ids: List[int], params: GenerationParams) -> Iterator[StreamEvent]:
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

        class _AbortCriteria(StoppingCriteria):
            """Lets the consumer stop generation (stop string matched, client disconnected)."""

            def __init__(self) -> None:
                self.event = threading.Event()

            def __call__(self, input_ids, scores, **kwargs):
                done = self.event.is_set()
                return torch.full((input_ids.shape[0],), done, dtype=torch.bool,
                                  device=input_ids.device)

        class _StepCounter(StoppingCriteria):
            """Exact completion-token count: called once per generated token."""

            def __init__(self) -> None:
                self.steps = 0

            def __call__(self, input_ids, scores, **kwargs):
                self.steps += 1
                return torch.zeros((input_ids.shape[0],), dtype=torch.bool, device=input_ids.device)

        if params.seed is not None:
            torch.manual_seed(params.seed)

        input_ids = torch.tensor([prompt_token_ids], dtype=torch.long, device=self.model.device)
        attention_mask = torch.ones_like(input_ids)

        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        abort = _AbortCriteria()
        counter = _StepCounter()

        gen_kwargs: Dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": params.max_new_tokens,
            "use_cache": True,
            "streamer": streamer,
            "stopping_criteria": StoppingCriteriaList([counter, abort]),
            "return_dict_in_generate": True,
            "do_sample": not params.greedy,
        }
        if not params.greedy:
            # Only set sampling knobs when sampling: transformers warns loudly (and in some
            # versions errors) when they are passed alongside do_sample=False.
            gen_kwargs["temperature"] = params.temperature
            gen_kwargs["top_p"] = params.top_p
            if params.top_k is not None:
                gen_kwargs["top_k"] = params.top_k
            if params.min_p is not None:
                gen_kwargs["min_p"] = params.min_p
        if params.repetition_penalty is not None:
            gen_kwargs["repetition_penalty"] = params.repetition_penalty

        pad_id = self.pad_token_id
        if pad_id is not None:
            gen_kwargs["pad_token_id"] = pad_id

        holder: Dict[str, Any] = {}

        def run() -> None:
            try:
                with torch.inference_mode():
                    holder["output"] = self.model.generate(**gen_kwargs)
            except BaseException as exc:  # noqa: BLE001 - surfaced to the consumer below
                holder["error"] = exc
            finally:
                # Unblock the iterator even when generate() died before emitting anything.
                streamer.end()

        thread = threading.Thread(target=run, name="airllm-generate", daemon=True)
        thread.start()

        counted = 0
        try:
            for text in streamer:
                if not text:
                    continue
                steps = counter.steps
                delta, counted = max(0, steps - counted), steps
                yield StreamEvent(text=text, tokens=delta)

            thread.join(timeout=_THREAD_JOIN_TIMEOUT_S)
            error = holder.get("error")
            if error is not None:
                raise error

            yield StreamEvent(
                text="",
                tokens=max(0, counter.steps - counted),
                finish_reason=self._finish_reason(holder.get("output"), counter.steps,
                                                  params.max_new_tokens),
            )
        finally:
            abort.event.set()
            if thread.is_alive():
                thread.join(timeout=_THREAD_JOIN_TIMEOUT_S)
                if thread.is_alive():
                    logger.warning("generation thread did not stop within %.0fs",
                                   _THREAD_JOIN_TIMEOUT_S)

    def _finish_reason(self, output: Any, steps: int, max_new_tokens: int) -> str:
        sequences = getattr(output, "sequences", None)
        if sequences is not None and sequences.shape[-1] > 0:
            last_token = int(sequences[0, -1].item())
            if last_token in self.eos_token_ids:
                return "stop"
        return "length" if steps >= max_new_tokens else "stop"

    def close(self) -> None:
        model, self.model = getattr(self, "model", None), None
        del model
        try:
            import gc

            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 - best-effort cleanup
            pass
