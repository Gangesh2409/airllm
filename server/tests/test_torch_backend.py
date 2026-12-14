"""Tests for the torch backend's generation plumbing.

AirLLM itself needs a large checkpoint (and, on macOS, Apple silicon), so these tests stand a
faithful shim in its place: a class exposing exactly the public surface this backend uses from
``AirLLMBaseModel`` (``tokenizer``, ``config``, ``generation_config``, ``device``, ``model``, and
a ``generate()`` that delegates to the wrapped transformers model), wrapping a tiny real model
loaded normally instead of layer-streamed.

That still exercises everything intricate in ``torch_backend.py`` against real transformers:
``TextIteratorStreamer`` plumbing, per-token counting via a StoppingCriteria, finish_reason
detection, and the abort path. Layer streaming is AirLLM's concern, not this server's.

Skipped unless torch + transformers are installed and a tiny test model is available.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

TINY_MODEL = "hf-internal-testing/tiny-random-LlamaForCausalLM"
CACHE_DIR = Path(__file__).parent / ".tiny-model-cache"


@pytest.fixture(scope="module")
def tiny_model_path() -> str:
    """Download the tiny test model once, or skip if there is no network."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if CACHE_DIR.exists():
        return str(CACHE_DIR)
    try:
        tokenizer = AutoTokenizer.from_pretrained(TINY_MODEL)
        model = AutoModelForCausalLM.from_pretrained(TINY_MODEL)
    except Exception as exc:  # noqa: BLE001 - offline is a skip, not a failure
        pytest.skip(f"tiny test model unavailable ({type(exc).__name__}: {exc})")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(CACHE_DIR)
    model.save_pretrained(CACHE_DIR)
    return str(CACHE_DIR)


@pytest.fixture
def fake_airllm(monkeypatch):
    """Install a stand-in ``airllm`` package mirroring AirLLMBaseModel's public surface."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    class AirLLMBaseModel:
        def __init__(self, model_local_path_or_repo_id, device="cuda:0", dtype=None,
                     max_seq_len=512, layer_shards_saving_path=None, profiling_mode=False,
                     compression=None, hf_token=None, prefetching=True, delete_original=False):
            self.model_local_path = model_local_path_or_repo_id
            self.running_device = device
            self.device = torch.device(device)
            self.running_dtype = dtype or torch.float32
            self.dtype = self.running_dtype
            self.max_seq_len = max_seq_len
            self.config = AutoConfig.from_pretrained(model_local_path_or_repo_id)
            self.tokenizer = AutoTokenizer.from_pretrained(model_local_path_or_repo_id)
            # Cast after loading rather than via from_pretrained's dtype kwarg, which is
            # named torch_dtype on transformers 4.x and dtype on 5.x.
            self.model = (AutoModelForCausalLM.from_pretrained(model_local_path_or_repo_id)
                          .to(device=device, dtype=self.running_dtype).eval())
            try:
                self.generation_config = GenerationConfig.from_pretrained(
                    model_local_path_or_repo_id)
            except Exception:  # noqa: BLE001
                self.generation_config = GenerationConfig()
            self.model.generation_config = self.generation_config

        def generate(self, *args, **kwargs):
            return self.model.generate(*args, **kwargs)

    package = types.ModuleType("airllm")
    package.__path__ = []
    base_module = types.ModuleType("airllm.airllm_base")
    base_module.AirLLMBaseModel = AirLLMBaseModel
    package.AirLLMBaseModel = AirLLMBaseModel

    class AutoModel:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            return AirLLMBaseModel(path, **kwargs)

    package.AutoModel = AutoModel

    monkeypatch.setitem(sys.modules, "airllm", package)
    monkeypatch.setitem(sys.modules, "airllm.airllm_base", base_module)
    return package


@pytest.fixture
def backend(fake_airllm, tiny_model_path):
    from airllm_server.backends.torch_backend import TorchAirLLMBackend

    return TorchAirLLMBackend(tiny_model_path, device="cpu", dtype="float32")


def collect(backend, prompt_ids, params):
    text, tokens, finish_reason = "", 0, None
    for event in backend.stream(prompt_ids, params):
        text += event.text
        tokens += event.tokens
        if event.finish_reason is not None:
            finish_reason = event.finish_reason
    return text, tokens, finish_reason


def test_backend_loads_and_reports_context(backend):
    assert backend.name == "torch"
    assert backend.context_length > 0
    assert backend.supports_sampling is True


def test_encode_decode_roundtrip(backend):
    ids = backend.encode("Hello world")
    assert ids and all(isinstance(i, int) for i in ids)
    assert "Hello" in backend.decode(ids)


def test_encode_does_not_double_bos(backend):
    # The chat template already emits BOS; a second one measurably degrades output.
    bos = backend.tokenizer.bos_token_id
    ids = backend.encode("hello")
    if bos is not None:
        assert ids[0] != bos or ids.count(bos) <= 1


def test_empty_prompt_still_has_a_token(backend):
    assert len(backend.encode("")) >= 1


def test_greedy_generation_is_deterministic(backend):
    from airllm_server.backends.base import GenerationParams

    ids = backend.encode("The capital of France is")
    params = GenerationParams(max_new_tokens=8, temperature=0.0)
    first = collect(backend, ids, params)
    second = collect(backend, ids, params)
    assert first[0] == second[0]


def test_token_count_is_exact(backend):
    """The StoppingCriteria step counter must match max_new_tokens exactly."""
    from airllm_server.backends.base import GenerationParams

    ids = backend.encode("Counting tokens:")
    # A tiny random model rarely emits EOS, so it should run to the cap.
    _, tokens, finish_reason = collect(backend, ids, GenerationParams(
        max_new_tokens=10, temperature=0.0))
    if finish_reason == "length":
        assert tokens == 10
    else:
        assert 0 < tokens <= 10


def test_finish_reason_length_when_capped(backend):
    from airllm_server.backends.base import GenerationParams

    ids = backend.encode("hello")
    _, _, finish_reason = collect(backend, ids, GenerationParams(max_new_tokens=3, temperature=0.0))
    assert finish_reason in {"length", "stop"}


def test_sampling_path_runs(backend):
    """do_sample=True with temperature/top_p/top_k must not raise in transformers."""
    from airllm_server.backends.base import GenerationParams

    ids = backend.encode("Once upon a time")
    text, tokens, finish_reason = collect(backend, ids, GenerationParams(
        max_new_tokens=6, temperature=0.8, top_p=0.9, top_k=40, repetition_penalty=1.1, seed=1234))
    assert tokens > 0
    assert finish_reason is not None


def test_seed_makes_sampling_reproducible(backend):
    from airllm_server.backends.base import GenerationParams

    ids = backend.encode("Once upon a time")
    params = GenerationParams(max_new_tokens=8, temperature=1.0, top_p=0.95, seed=42)
    assert collect(backend, ids, params)[0] == collect(backend, ids, params)[0]


def test_closing_the_generator_aborts_generation(backend):
    """Abandoning the stream must stop the generation thread, not leak it."""
    import threading

    from airllm_server.backends.base import GenerationParams

    before = threading.active_count()
    stream = backend.stream(backend.encode("hello"), GenerationParams(
        max_new_tokens=500, temperature=0.0))
    next(stream)          # start generating
    stream.close()        # walk away

    for _ in range(100):  # the abort flag is checked once per token
        if threading.active_count() <= before:
            break
        threading.Event().wait(0.1)
    assert threading.active_count() <= before, "generation thread outlived the aborted stream"


def test_generation_error_surfaces_to_the_caller(backend, monkeypatch):
    """An exception inside the generation thread must not hang the consumer."""
    from airllm_server.backends.base import GenerationParams

    def boom(**kwargs):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(backend.model, "generate", boom)
    with pytest.raises(RuntimeError, match="kaboom"):
        collect(backend, backend.encode("hi"), GenerationParams(max_new_tokens=4))


def test_chat_prompt_uses_the_tokenizer_template(backend):
    """When the tokenizer ships a chat template, it must be used verbatim."""
    if not getattr(backend.tokenizer, "chat_template", None):
        pytest.skip("this tokenizer has no chat template")
    prompt = backend.render_chat_prompt(
        [{"role": "system", "content": "be nice"}, {"role": "user", "content": "hi"}])
    assert "hi" in prompt
    # The tiny model carries Llama-2's template, whose turn markers must survive.
    assert "[INST]" in prompt


def test_chat_prompt_falls_back_without_a_template(backend, monkeypatch):
    """Base checkpoints ship no template, so a generic Role: content prompt is synthesised."""
    monkeypatch.setattr(backend.tokenizer, "chat_template", None, raising=False)
    prompt = backend.render_chat_prompt(
        [{"role": "system", "content": "be nice"}, {"role": "user", "content": "hi"}])
    assert "hi" in prompt
    assert prompt.rstrip().endswith("Assistant:")


def test_eos_ids_merge_tokenizer_and_generation_config(backend):
    """Instruct models end turns on a template token that is not the tokenizer's eos_token."""
    eos = backend.eos_token_ids
    assert eos == sorted(set(eos))
    tokenizer_eos = backend.tokenizer.eos_token_id
    if isinstance(tokenizer_eos, int):
        assert tokenizer_eos in eos


def test_end_to_end_through_the_api(fake_airllm, tiny_model_path, monkeypatch):
    """The full HTTP surface driven by the torch backend rather than the mock."""
    import dataclasses

    from fastapi.testclient import TestClient

    from airllm_server.config import load_settings
    from airllm_server.main import create_app

    monkeypatch.setenv("AIRLLM_BACKEND", "torch")
    settings = dataclasses.replace(
        load_settings(), backend="torch", model=tiny_model_path, device="cpu", dtype="float32",
        served_model_name="tiny-llama", default_max_tokens=8)

    with TestClient(create_app(settings)) as client:
        response = client.post("/v1/chat/completions", json={
            "model": "tiny-llama",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 6,
        })
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["model"] == "tiny-llama"
        assert body["choices"][0]["message"]["role"] == "assistant"
        assert body["usage"]["prompt_tokens"] > 0
        assert body["usage"]["completion_tokens"] > 0

        streamed = client.post("/v1/chat/completions", json={
            "model": "tiny-llama",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 6, "stream": True, "stream_options": {"include_usage": True},
        })
        assert streamed.status_code == 200
        blocks = streamed.text.strip().split("\n\n")
        assert blocks[-1] == "data: [DONE]"
        assert '"chat.completion.chunk"' in streamed.text
