"""CLI entry point: ``python -m airllm_server`` / ``airllm-server``.

Flags mirror the ``AIRLLM_*`` environment variables and win over them.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from typing import List, Optional

_FLAG_TO_ENV = {
    "model": "AIRLLM_MODEL",
    "served_model_name": "AIRLLM_SERVED_MODEL_NAME",
    "extra_models": "AIRLLM_EXTRA_MODELS",
    "backend": "AIRLLM_BACKEND",
    "device": "AIRLLM_DEVICE",
    "dtype": "AIRLLM_DTYPE",
    "compression": "AIRLLM_COMPRESSION",
    "layer_shards_path": "AIRLLM_LAYER_SHARDS_PATH",
    "hf_token": "AIRLLM_HF_TOKEN",
    "max_context_len": "AIRLLM_MAX_CONTEXT_LEN",
    "default_max_tokens": "AIRLLM_DEFAULT_MAX_TOKENS",
    "max_max_tokens": "AIRLLM_MAX_MAX_TOKENS",
    "api_key": "AIRLLM_API_KEY",
    "host": "AIRLLM_HOST",
    "port": "AIRLLM_PORT",
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="airllm-server",
        description="OpenAI-compatible API server backed by AirLLM layer-streaming inference.",
    )
    parser.add_argument("--model", help="HuggingFace repo id or local checkpoint path to serve")
    parser.add_argument("--served-model-name", help="name reported to clients via /v1/models")
    parser.add_argument("--extra-models", help="comma-separated additional models clients may request")
    parser.add_argument("--backend", choices=["auto", "torch", "mlx", "mock"],
                        help="inference backend (default: auto)")
    parser.add_argument("--device", help="torch device, e.g. cuda:0, mps, cpu")
    parser.add_argument("--dtype", help="torch dtype, e.g. bfloat16, float16, float32")
    parser.add_argument("--compression", choices=["4bit", "8bit"],
                        help="quantize the on-disk layer shards (needs bitsandbytes, CUDA only)")
    parser.add_argument("--layer-shards-path", help="where AirLLM stores the per-layer shards")
    parser.add_argument("--hf-token", help="HuggingFace token, for gated checkpoints")
    parser.add_argument("--max-context-len", type=int, help="override the model's context window")
    parser.add_argument("--default-max-tokens", type=int,
                        help="completion length when a request omits max_tokens (default: 256)")
    parser.add_argument("--max-max-tokens", type=int, help="hard cap on max_tokens per request")
    parser.add_argument("--api-key", help="comma-separated API keys clients must present")
    parser.add_argument("--host", help="bind address (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, help="bind port (default: 8000)")
    parser.add_argument("--preload", action="store_true",
                        help="load the model at startup instead of on the first request")
    parser.add_argument("--no-prefetching", action="store_true",
                        help="disable AirLLM's overlap of layer loading with compute")
    parser.add_argument("--profiling", action="store_true", help="log AirLLM layer timings")
    parser.add_argument("--lenient-params", action="store_true",
                        help="ignore unsupported OpenAI params (presence_penalty, logit_bias, "
                             "...) instead of rejecting them")
    parser.add_argument("--log-level", default="info",
                        choices=["critical", "error", "warning", "info", "debug"])
    parser.add_argument("--reload", action="store_true", help="uvicorn auto-reload (development)")
    parser.add_argument("--doctor", action="store_true",
                        help="check this machine's setup (torch, CUDA/MPS, airllm, disk) and exit")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = _parser().parse_args(argv)

    for flag, env_name in _FLAG_TO_ENV.items():
        value = getattr(args, flag, None)
        if value is not None:
            os.environ[env_name] = str(value)
    if args.preload:
        os.environ["AIRLLM_PRELOAD"] = "true"
    if args.no_prefetching:
        os.environ["AIRLLM_PREFETCHING"] = "false"
    if args.profiling:
        os.environ["AIRLLM_PROFILING"] = "true"
    if args.lenient_params:
        os.environ["AIRLLM_STRICT_PARAMS"] = "false"

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    )

    # Imported after the env is set so Settings picks up the flags.
    from .config import get_settings

    settings = get_settings()

    if args.doctor:
        from .platform_support import FAIL, format_checks, run_checks

        checks = run_checks(settings)
        print(format_checks(checks))
        return 1 if any(check.status == FAIL for check in checks) else 0

    try:
        import uvicorn
    except ImportError:
        print("uvicorn is required to run the server: pip install 'uvicorn[standard]'",
              file=sys.stderr)
        return 1
    uvicorn.run(
        "airllm_server.main:app",
        host=settings.host,
        port=settings.port,
        log_level=args.log_level,
        reload=args.reload,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
