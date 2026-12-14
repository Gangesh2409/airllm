"""Tokenisation shared by the backends that carry a HuggingFace tokenizer.

Both AirLLM paths expose ``model.tokenizer``, so encoding, decoding and chat-template
rendering are identical between them; only the generation loop differs.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from ..chat import fallback_chat_prompt
from ..errors import invalid_request


class HFTokenizerMixin:
    """Expects ``self.tokenizer`` to be a HuggingFace tokenizer."""

    tokenizer: Any

    def encode(self, text: str) -> List[int]:
        # add_special_tokens=False: a chat template already emits BOS/role markers, so letting
        # the tokenizer add another BOS would double it and measurably degrade output.
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        if not ids:
            # An empty prompt has no tokens to attend to; seed it with BOS (or EOS) so the
            # forward pass has something to consume.
            seed = self.tokenizer.bos_token_id
            if seed is None:
                seed = self.tokenizer.eos_token_id
            ids = [seed] if seed is not None else []
        return list(ids)

    def decode(self, token_ids: Sequence[int]) -> str:
        return self.tokenizer.decode(list(token_ids), skip_special_tokens=True)

    @property
    def eos_token_ids(self) -> List[int]:
        ids: List[int] = []
        eos = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(eos, int):
            ids.append(eos)
        elif isinstance(eos, (list, tuple)):
            ids.extend(int(x) for x in eos)

        # Instruct models commonly end a turn on a template token that is not the tokenizer's
        # eos_token (Llama 3's <|eot_id|>, Qwen's <|im_end|>). generation_config records those.
        gen_config = getattr(getattr(self, "model", None), "generation_config", None)
        extra = getattr(gen_config, "eos_token_id", None)
        if isinstance(extra, int):
            ids.append(extra)
        elif isinstance(extra, (list, tuple)):
            ids.extend(int(x) for x in extra)

        return sorted(set(ids))

    @property
    def pad_token_id(self) -> Optional[int]:
        pad = getattr(self.tokenizer, "pad_token_id", None)
        if pad is not None:
            return pad
        eos = self.eos_token_ids
        return eos[0] if eos else None

    def render_chat_prompt(
        self,
        messages: List[Dict[str, Any]],
        *,
        template_kwargs: Optional[Dict[str, Any]] = None,
    ) -> str:
        template = getattr(self.tokenizer, "chat_template", None)
        if not template:
            return fallback_chat_prompt(messages)
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                **(template_kwargs or {}),
            )
        except Exception as exc:
            # A template can legitimately reject a message sequence (e.g. Mistral's templates
            # forbid a system message or require strict user/assistant alternation). That is a
            # client-side problem, so report it as one instead of a 500.
            raise invalid_request(
                f"The model's chat template rejected these messages: {exc}",
                param="messages",
            ) from exc

    @property
    def context_length(self) -> int:
        config = getattr(getattr(self, "model", None), "config", None)
        for attr in ("max_position_embeddings", "n_positions", "seq_length", "max_seq_len"):
            value = getattr(config, attr, None)
            if isinstance(value, int) and value > 0:
                return value
        model_max = getattr(self.tokenizer, "model_max_length", None)
        # Tokenizers use a sentinel of ~1e30 to mean "no limit"; ignore that.
        if isinstance(model_max, int) and 0 < model_max < 10**6:
            return model_max
        return 4096
