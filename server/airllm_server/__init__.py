"""OpenAI-compatible API server backed by AirLLM layer-streaming inference."""

__version__ = "0.1.0"

__all__ = ["__version__", "create_app"]


def create_app(settings=None):
    """Lazy re-export so ``import airllm_server`` does not pull in FastAPI."""
    from .main import create_app as _create_app

    return _create_app(settings)
