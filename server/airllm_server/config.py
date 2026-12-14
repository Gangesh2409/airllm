"""Environment-driven configuration.

Every knob is an ``AIRLLM_*`` environment variable so the server can be configured in a
container without a config file. Read once at startup via :func:`get_settings`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from typing import List, Optional


def _env(name: str, default: Optional[str] = None) -> Optional[str]:
    value = os.environ.get(name)
    if value is None:
        return default
    value = value.strip()
    return value if value else default


def _env_bool(name: str, default: bool) -> bool:
    raw = _env(name)
    if raw is None:
        return default
    return raw.lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: Optional[int]) -> Optional[int]:
    raw = _env(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def _env_list(name: str) -> List[str]:
    raw = _env(name)
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    """Resolved server settings."""

    # --- model ---
    model: str = "Qwen/Qwen2.5-7B-Instruct"
    """HuggingFace repo id or local checkpoint path served by default."""

    served_model_name: Optional[str] = None
    """Public alias reported by /v1/models. Defaults to ``model``."""

    extra_models: List[str] = field(default_factory=list)
    """Additional repo ids/paths clients may request. Loaded on demand, one at a time."""

    # --- backend ---
    backend: str = "auto"
    """``auto`` | ``torch`` | ``mlx`` | ``mock``."""

    device: Optional[str] = None
    """Torch device for the torch backend. Defaults to cuda:0 / mps / cpu by availability."""

    dtype: Optional[str] = None
    """Torch dtype name (e.g. ``bfloat16``). Defaults to the checkpoint's own dtype."""

    compression: Optional[str] = None
    """``4bit`` or ``8bit`` block-wise quantization of the on-disk shards (needs bitsandbytes)."""

    layer_shards_saving_path: Optional[str] = None
    """Where AirLLM writes the per-layer shards. Defaults to next to the HF cache."""

    hf_token: Optional[str] = None
    prefetching: bool = True
    profiling_mode: bool = False
    delete_original: bool = False
    """Delete the original checkpoint after splitting. Saves disk, but forces a re-download."""

    trust_remote_code: bool = True

    # --- limits ---
    max_context_len: Optional[int] = None
    """Context window. Defaults to the model config's max_position_embeddings."""

    default_max_tokens: int = 256
    """Completion length used when a request omits max_tokens. AirLLM is slow per token,
    so this deliberately does not default to "fill the context window"."""

    max_max_tokens: Optional[int] = None
    """Hard ceiling on a single request's max_tokens, whatever the client asks for."""

    max_queue_size: int = 32
    """Requests allowed to wait for the generation slot before the server returns 503."""

    default_temperature: float = 1.0
    """Temperature applied when a request omits it. 1.0 matches OpenAI; 0.0 is greedy."""

    strict_params: bool = True
    """Reject OpenAI parameters this server cannot honour (presence_penalty, logit_bias, ...)
    with a 400. Set false to ignore them with a log warning instead, for clients that always
    send them."""

    # --- server ---
    host: str = "0.0.0.0"
    port: int = 8000
    api_keys: List[str] = field(default_factory=list)
    """When non-empty, requests must send a matching ``Authorization: Bearer <key>``."""

    cors_origins: List[str] = field(default_factory=lambda: ["*"])
    preload: bool = False
    """Load the default model at startup instead of on the first request."""

    @property
    def public_model_name(self) -> str:
        return self.served_model_name or self.model

    @property
    def model_aliases(self) -> List[str]:
        """Every model id a client is allowed to ask for."""
        names = [self.public_model_name]
        if self.model != self.public_model_name:
            names.append(self.model)
        for extra in self.extra_models:
            if extra not in names:
                names.append(extra)
        return names

    def resolve_model(self, requested: Optional[str]) -> str:
        """Map a client-supplied model name onto a checkpoint path/repo id.

        Unknown names raise KeyError so the API layer can return a 404, matching OpenAI.
        """
        if not requested:
            return self.model
        if requested in (self.public_model_name, self.model):
            return self.model
        if requested in self.extra_models:
            return requested
        raise KeyError(requested)


def load_settings() -> Settings:
    compression = _env("AIRLLM_COMPRESSION")
    if compression is not None and compression not in {"4bit", "8bit"}:
        raise ValueError(f"AIRLLM_COMPRESSION must be '4bit' or '8bit', got {compression!r}")

    backend = (_env("AIRLLM_BACKEND", "auto") or "auto").lower()
    if backend not in {"auto", "torch", "mlx", "mock"}:
        raise ValueError(f"AIRLLM_BACKEND must be auto|torch|mlx|mock, got {backend!r}")

    default_model = "Qwen/Qwen2.5-7B-Instruct" if backend != "mock" else "mock-model"

    return Settings(
        model=_env("AIRLLM_MODEL", default_model),
        served_model_name=_env("AIRLLM_SERVED_MODEL_NAME"),
        extra_models=_env_list("AIRLLM_EXTRA_MODELS"),
        backend=backend,
        device=_env("AIRLLM_DEVICE"),
        dtype=_env("AIRLLM_DTYPE"),
        compression=compression,
        layer_shards_saving_path=_env("AIRLLM_LAYER_SHARDS_PATH"),
        hf_token=_env("AIRLLM_HF_TOKEN") or _env("HF_TOKEN"),
        prefetching=_env_bool("AIRLLM_PREFETCHING", True),
        profiling_mode=_env_bool("AIRLLM_PROFILING", False),
        delete_original=_env_bool("AIRLLM_DELETE_ORIGINAL", False),
        trust_remote_code=_env_bool("AIRLLM_TRUST_REMOTE_CODE", True),
        max_context_len=_env_int("AIRLLM_MAX_CONTEXT_LEN", None),
        default_max_tokens=_env_int("AIRLLM_DEFAULT_MAX_TOKENS", 256),
        max_max_tokens=_env_int("AIRLLM_MAX_MAX_TOKENS", None),
        max_queue_size=_env_int("AIRLLM_MAX_QUEUE_SIZE", 32),
        default_temperature=float(_env("AIRLLM_DEFAULT_TEMPERATURE", "1.0")),
        strict_params=_env_bool("AIRLLM_STRICT_PARAMS", True),
        host=_env("AIRLLM_HOST", "0.0.0.0"),
        port=_env_int("AIRLLM_PORT", 8000),
        api_keys=_env_list("AIRLLM_API_KEY"),
        cors_origins=_env_list("AIRLLM_CORS_ORIGINS") or ["*"],
        preload=_env_bool("AIRLLM_PRELOAD", False),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()
