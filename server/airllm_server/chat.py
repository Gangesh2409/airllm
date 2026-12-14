"""Chat message normalisation and prompt fallback."""

from __future__ import annotations

from typing import Any, Dict, List

from .errors import invalid_request, unsupported
from .schemas import ChatMessage

_ALLOWED_ROLES = {"system", "developer", "user", "assistant", "tool", "function"}


def normalize_messages(messages: List[ChatMessage]) -> List[Dict[str, Any]]:
    """Flatten OpenAI messages into ``{"role", "content"}`` dicts with string content.

    OpenAI allows ``content`` to be an array of typed parts. Text parts are concatenated;
    anything else (images, audio, files) is rejected, since AirLLM serves text-only causal LMs.
    """
    if not messages:
        raise invalid_request("'messages' must contain at least one message.", param="messages")

    out: List[Dict[str, Any]] = []
    for i, message in enumerate(messages):
        role = message.role
        if role not in _ALLOWED_ROLES:
            raise invalid_request(
                f"messages[{i}].role must be one of {sorted(_ALLOWED_ROLES)}, got {role!r}.",
                param=f"messages[{i}].role",
            )
        if message.tool_calls:
            raise unsupported("Tool calling", param=f"messages[{i}].tool_calls")

        content = message.content
        if content is None:
            text = ""
        elif isinstance(content, str):
            text = content
        else:
            chunks: List[str] = []
            for j, part in enumerate(content):
                part_type = part.get("type") if isinstance(part, dict) else None
                if part_type == "text":
                    chunks.append(str(part.get("text", "")))
                elif part_type is None and isinstance(part, dict) and "text" in part:
                    chunks.append(str(part["text"]))
                else:
                    raise unsupported(
                        f"Message content of type {part_type!r}",
                        param=f"messages[{i}].content[{j}]",
                        hint="This server serves text-only causal language models.",
                    )
            text = "".join(chunks)

        entry: Dict[str, Any] = {"role": role, "content": text}
        if message.name:
            entry["name"] = message.name
        out.append(entry)

    return out


def fallback_chat_prompt(messages: List[Dict[str, Any]]) -> str:
    """Generic prompt for base models whose tokenizer ships no chat template.

    Plain ``Role: content`` turns with a trailing ``Assistant:``. Not equivalent to a tuned
    model's real template — it exists so base checkpoints are usable, and the README says so.
    """
    lines: List[str] = []
    for message in messages:
        role = message["role"]
        label = {
            "system": "System",
            "developer": "System",
            "user": "User",
            "assistant": "Assistant",
            "tool": "Tool",
            "function": "Tool",
        }.get(role, role.capitalize())
        content = message["content"].strip()
        lines.append(f"{label}: {content}" if content else f"{label}:")
    lines.append("Assistant:")
    return "\n\n".join(lines)
