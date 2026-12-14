"""Backend selection and construction."""

from __future__ import annotations

import logging
import sys
from importlib import util as importlib_util

from ..config import Settings
from ..errors import internal_error
from .base import Backend, GenerationParams, StreamEvent

logger = logging.getLogger(__name__)

__all__ = ["Backend", "GenerationParams", "StreamEvent", "build_backend", "resolve_backend_name"]


def _installed(module: str) -> bool:
    try:
        return importlib_util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def resolve_backend_name(settings: Settings) -> str:
    """Decide which backend ``auto`` means on this machine."""
    if settings.backend != "auto":
        return settings.backend

    if sys.platform == "darwin":
        # airllm's package __init__ imports mlx on macOS, so without mlx neither AirLLM
        # backend can even be imported (this is the case on Intel Macs, where mlx has no wheel).
        if _installed("mlx"):
            return "mlx"
        raise internal_error(
            "On macOS AirLLM requires MLX (Apple silicon only): `pip install mlx`. "
            "Set AIRLLM_BACKEND=mock to run the server without a model, or run this server on "
            "a machine with a CUDA GPU."
        )

    if _installed("torch"):
        return "torch"
    raise internal_error(
        "No inference backend available: `pip install airllm` (which installs torch), or set "
        "AIRLLM_BACKEND=mock."
    )


def build_backend(model_path: str, settings: Settings) -> Backend:
    """Load ``model_path`` with the configured backend. Blocking and slow — call off the loop."""
    name = resolve_backend_name(settings)
    logger.info("using %r backend for %s", name, model_path)

    if name == "mock":
        from .mock_backend import MockBackend

        return MockBackend(model_path, context_length=settings.max_context_len or 4096)

    if name == "mlx":
        from .mlx_backend import MlxAirLLMBackend

        return MlxAirLLMBackend(
            model_path,
            compression=settings.compression,
            layer_shards_saving_path=settings.layer_shards_saving_path,
            hf_token=settings.hf_token,
            profiling_mode=settings.profiling_mode,
            delete_original=settings.delete_original,
            max_context_len=settings.max_context_len,
        )

    if name == "torch":
        from .torch_backend import TorchAirLLMBackend

        return TorchAirLLMBackend(
            model_path,
            device=settings.device,
            dtype=settings.dtype,
            compression=settings.compression,
            layer_shards_saving_path=settings.layer_shards_saving_path,
            hf_token=settings.hf_token,
            prefetching=settings.prefetching,
            profiling_mode=settings.profiling_mode,
            delete_original=settings.delete_original,
            max_context_len=settings.max_context_len,
        )

    raise internal_error(f"Unknown backend {name!r}.")
