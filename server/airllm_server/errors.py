"""OpenAI-shaped error envelope.

OpenAI clients parse ``{"error": {"message", "type", "param", "code"}}``, so raising a bare
FastAPI HTTPException (which serialises to ``{"detail": ...}``) breaks their error handling.
Everything in this server raises :class:`APIError` instead.
"""

from __future__ import annotations

from typing import Any, Dict, Optional


class APIError(Exception):
    """An error that renders as an OpenAI API error response."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 400,
        err_type: str = "invalid_request_error",
        param: Optional[str] = None,
        code: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.err_type = err_type
        self.param = param
        self.code = code

    def to_dict(self) -> Dict[str, Any]:
        return {
            "error": {
                "message": self.message,
                "type": self.err_type,
                "param": self.param,
                "code": self.code,
            }
        }


def invalid_request(message: str, *, param: Optional[str] = None, code: Optional[str] = None) -> APIError:
    return APIError(message, status_code=400, err_type="invalid_request_error", param=param, code=code)


def unsupported(feature: str, *, param: Optional[str] = None, hint: str = "") -> APIError:
    """400 for a real OpenAI parameter this server cannot honour.

    Failing loudly beats silently ignoring a sampling or output-format parameter: a client
    that asked for JSON-only output and got prose would otherwise fail much further away.
    """
    message = f"{feature} is not supported by the AirLLM backend."
    if hint:
        message = f"{message} {hint}"
    return APIError(message, status_code=400, err_type="invalid_request_error", param=param,
                    code="unsupported_parameter")


def model_not_found(model: str, available: Optional[list] = None) -> APIError:
    message = f"The model '{model}' does not exist."
    if available:
        message += " Available models: " + ", ".join(available) + "."
    return APIError(message, status_code=404, err_type="invalid_request_error", param="model",
                    code="model_not_found")


def context_length_exceeded(prompt_tokens: int, max_tokens: int, context_len: int) -> APIError:
    return APIError(
        f"This model's maximum context length is {context_len} tokens, however you requested "
        f"{prompt_tokens + max_tokens} tokens ({prompt_tokens} in the messages, "
        f"{max_tokens} in the completion). Please reduce the length of the messages or completion.",
        status_code=400,
        err_type="invalid_request_error",
        param="messages",
        code="context_length_exceeded",
    )


def server_overloaded(queue_size: int) -> APIError:
    return APIError(
        f"The server is at capacity: {queue_size} requests are already queued for the single "
        f"AirLLM generation slot. Please retry shortly.",
        status_code=503,
        err_type="server_error",
        code="server_overloaded",
    )


def internal_error(message: str) -> APIError:
    return APIError(message, status_code=500, err_type="server_error", code="internal_error")
