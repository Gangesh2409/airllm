"""End-to-end tests of the OpenAI-compatible surface, against the mock backend."""

from __future__ import annotations

import json

import pytest


def sse_events(response) -> list:
    """Parse an SSE body into the list of JSON payloads, asserting the [DONE] terminator."""
    raw = response.text.strip().split("\n\n")
    assert raw[-1] == "data: [DONE]", f"stream did not end with [DONE]: {raw[-1]!r}"
    events = []
    for block in raw[:-1]:
        assert block.startswith("data: "), block
        events.append(json.loads(block[len("data: "):]))
    return events


# --------------------------------------------------------------------------------------
# models / health
# --------------------------------------------------------------------------------------


def test_list_models(client):
    body = client.get("/v1/models").json()
    assert body["object"] == "list"
    assert [m["id"] for m in body["data"]] == ["mock-model"]
    assert body["data"][0]["object"] == "model"


def test_retrieve_model(client):
    assert client.get("/v1/models/mock-model").json()["id"] == "mock-model"


def test_retrieve_unknown_model_is_404(client):
    response = client.get("/v1/models/nope")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "model_not_found"


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["backend"] == "mock"


def test_served_model_name_is_the_public_alias(make_client):
    client = make_client(served_model_name="gpt-4o-mini")
    assert [m["id"] for m in client.get("/v1/models").json()["data"]] == ["gpt-4o-mini", "mock-model"]
    body = client.post("/v1/chat/completions", json={
        "model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]}).json()
    assert body["model"] == "gpt-4o-mini"


# --------------------------------------------------------------------------------------
# chat completions, non-streaming
# --------------------------------------------------------------------------------------


def test_chat_completion_shape(client):
    response = client.post("/v1/chat/completions", json={
        "model": "mock-model",
        "messages": [{"role": "system", "content": "be brief"},
                     {"role": "user", "content": "hello"}],
    })
    assert response.status_code == 200
    body = response.json()

    assert body["object"] == "chat.completion"
    assert body["id"].startswith("chatcmpl-")
    assert body["model"] == "mock-model"
    assert body["system_fingerprint"].startswith("fp_")
    assert isinstance(body["created"], int)

    choice = body["choices"][0]
    assert choice["index"] == 0
    assert choice["message"]["role"] == "assistant"
    assert "AirLLM mock backend" in choice["message"]["content"]
    assert choice["finish_reason"] == "stop"

    usage = body["usage"]
    assert usage["prompt_tokens"] > 0
    assert usage["completion_tokens"] > 0
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]


def test_model_defaults_when_omitted(client):
    body = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}]}).json()
    assert body["choices"][0]["message"]["content"]


def test_max_tokens_truncates_and_reports_length(client):
    body = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}], "max_tokens": 3}).json()
    assert body["choices"][0]["finish_reason"] == "length"
    assert body["usage"]["completion_tokens"] == 3


def test_max_completion_tokens_is_honoured(client):
    body = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 2}).json()
    assert body["usage"]["completion_tokens"] == 2


def test_stop_sequence_truncates_before_the_match(client, monkeypatch):
    monkeypatch.setenv("AIRLLM_MOCK_RESPONSE", "alpha beta STOPHERE gamma")
    body = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}], "stop": "STOPHERE"}).json()
    content = body["choices"][0]["message"]["content"]
    assert "STOPHERE" not in content
    assert content.strip() == "alpha beta"
    assert body["choices"][0]["finish_reason"] == "stop"


def test_stop_sequence_spanning_two_chunks(client, monkeypatch):
    # "<|end|>" is split across mock tokens, so the filter must join chunks to see it.
    monkeypatch.setenv("AIRLLM_MOCK_RESPONSE", "keep this <|end|> drop that")
    body = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}], "stop": ["<|end|>"]}).json()
    content = body["choices"][0]["message"]["content"]
    assert "drop" not in content
    assert content.strip() == "keep this"


def test_n_returns_multiple_choices(client):
    body = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}], "n": 3, "max_tokens": 2}).json()
    assert [c["index"] for c in body["choices"]] == [0, 1, 2]
    assert body["usage"]["completion_tokens"] == 6


def test_prompt_tokens_counted_once_regardless_of_n(client):
    """OpenAI reports prompt_tokens for the prompt itself, not multiplied by n."""
    single = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2}).json()
    triple = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}], "n": 3, "max_tokens": 2}).json()
    assert triple["usage"]["prompt_tokens"] == single["usage"]["prompt_tokens"]


def test_bad_request_does_not_load_the_model(make_client):
    """Validation must happen before the (multi-gigabyte) model load, not after."""
    client = make_client()
    assert client.get("/health").json()["loaded_model"] is None

    rejected = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}], "logit_bias": {"5": 1.0}})
    assert rejected.status_code == 400
    assert client.get("/health").json()["loaded_model"] is None, \
        "the model was loaded before the request was rejected"

    assert client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}).status_code == 200
    assert client.get("/health").json()["loaded_model"] == "mock-model"


def test_content_parts_are_flattened(client):
    body = client.post("/v1/chat/completions", json={"messages": [
        {"role": "user", "content": [{"type": "text", "text": "part one "},
                                     {"type": "text", "text": "part two"}]}]})
    assert body.status_code == 200


def test_image_content_is_rejected(client):
    response = client.post("/v1/chat/completions", json={"messages": [
        {"role": "user", "content": [{"type": "image_url",
                                      "image_url": {"url": "http://x/y.png"}}]}]})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "unsupported_parameter"


def test_empty_messages_is_rejected(client):
    response = client.post("/v1/chat/completions", json={"messages": []})
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"


def test_unknown_model_is_404(client):
    response = client.post("/v1/chat/completions", json={
        "model": "llama-99b", "messages": [{"role": "user", "content": "hi"}]})
    assert response.status_code == 404
    assert response.json()["error"]["param"] == "model"


def test_unknown_fields_are_ignored(client):
    # Real clients send fields this server has never heard of; a 422 would break them.
    response = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}],
        "parallel_tool_calls": True, "metadata": {"trace": "abc"}, "store": False})
    assert response.status_code == 200


# --------------------------------------------------------------------------------------
# rejected parameters
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("payload,param", [
    ({"tools": [{"type": "function", "function": {"name": "f"}}]}, "tools"),
    ({"logprobs": True}, "logprobs"),
    ({"response_format": {"type": "json_object"}}, "response_format"),
    ({"presence_penalty": 0.5}, "presence_penalty"),
    ({"frequency_penalty": 0.5}, "frequency_penalty"),
    ({"logit_bias": {"123": 1.0}}, "logit_bias"),
])
def test_unsupported_parameters_are_rejected(client, payload, param):
    response = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}], **payload})
    assert response.status_code == 400, response.text
    assert response.json()["error"]["param"] == param


def test_zero_penalties_are_accepted(client):
    # Clients that always send 0.0 must not be rejected.
    response = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}],
        "presence_penalty": 0.0, "frequency_penalty": 0.0})
    assert response.status_code == 200


def test_lenient_mode_ignores_unsupported_sampling_params(make_client):
    client = make_client(strict_params=False)
    response = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}], "presence_penalty": 0.9})
    assert response.status_code == 200


def test_context_length_exceeded(make_client):
    client = make_client(max_context_len=16)
    response = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "word " * 50}], "max_tokens": 8})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "context_length_exceeded"


def test_max_tokens_clamped_to_remaining_context(make_client):
    client = make_client(max_context_len=32, default_max_tokens=1000)
    body = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}]}).json()
    assert body["usage"]["prompt_tokens"] + body["usage"]["completion_tokens"] <= 32


def test_max_max_tokens_caps_requests(make_client):
    client = make_client(max_max_tokens=4)
    body = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100}).json()
    assert body["usage"]["completion_tokens"] == 4


# --------------------------------------------------------------------------------------
# chat completions, streaming
# --------------------------------------------------------------------------------------


def test_chat_stream_structure(client):
    response = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}], "stream": True, "max_tokens": 5})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")

    events = sse_events(response)
    assert all(e["object"] == "chat.completion.chunk" for e in events)
    assert len({e["id"] for e in events}) == 1

    assert events[0]["choices"][0]["delta"]["role"] == "assistant"
    assert events[-1]["choices"][0]["finish_reason"] == "length"
    assert "usage" not in events[-1]

    # max_tokens=5 -> the first five mock tokens, reassembled in order.
    text = "".join(e["choices"][0]["delta"].get("content", "") for e in events)
    assert text == "This is the AirLLM mock"


def test_stream_matches_non_stream_text(client):
    streamed = "".join(
        e["choices"][0]["delta"].get("content", "")
        for e in sse_events(client.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": "hi"}], "stream": True})))
    whole = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}]}).json()["choices"][0]["message"]["content"]
    assert streamed == whole


def test_stream_include_usage_adds_a_final_usage_chunk(client):
    events = sse_events(client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}], "stream": True, "max_tokens": 4,
        "stream_options": {"include_usage": True}}))
    last = events[-1]
    assert last["choices"] == []
    assert last["usage"]["completion_tokens"] == 4
    assert last["usage"]["total_tokens"] == (
        last["usage"]["prompt_tokens"] + last["usage"]["completion_tokens"])


def test_stream_stop_sequence(client, monkeypatch):
    monkeypatch.setenv("AIRLLM_MOCK_RESPONSE", "visible text HALT hidden text")
    events = sse_events(client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}], "stream": True, "stop": "HALT"}))
    text = "".join(e["choices"][0]["delta"].get("content", "") for e in events)
    assert "HALT" not in text and "hidden" not in text
    assert text.strip() == "visible text"
    assert events[-1]["choices"][0]["finish_reason"] == "stop"


def test_stream_with_n_emits_each_choice_index(client):
    events = sse_events(client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}], "stream": True, "n": 2,
        "max_tokens": 2}))
    indices = {e["choices"][0]["index"] for e in events if e["choices"]}
    assert indices == {0, 1}


# --------------------------------------------------------------------------------------
# legacy completions
# --------------------------------------------------------------------------------------


def test_completion_shape(client):
    body = client.post("/v1/completions", json={"prompt": "Once upon a time"}).json()
    assert body["object"] == "text_completion"
    assert body["id"].startswith("cmpl-")
    assert body["choices"][0]["text"]
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["usage"]["prompt_tokens"] == 4


def test_completion_echo_prefixes_the_prompt(client):
    body = client.post("/v1/completions", json={
        "prompt": "PREFIX:", "echo": True, "max_tokens": 2}).json()
    assert body["choices"][0]["text"].startswith("PREFIX:")


def test_completion_batch_prompts(client):
    body = client.post("/v1/completions", json={
        "prompt": ["one", "two", "three"], "max_tokens": 2}).json()
    assert [c["index"] for c in body["choices"]] == [0, 1, 2]
    assert body["usage"]["prompt_tokens"] == 3


def test_completion_accepts_token_ids(client):
    body = client.post("/v1/completions", json={"prompt": [1, 2, 3], "max_tokens": 2}).json()
    assert body["usage"]["prompt_tokens"] == 3


def test_completion_stream(client):
    events = sse_events(client.post("/v1/completions", json={
        "prompt": "hello", "stream": True, "max_tokens": 4}))
    assert all(e["object"] == "text_completion" for e in events)
    assert "".join(e["choices"][0]["text"] for e in events if e["choices"])
    assert events[-1]["choices"][0]["finish_reason"] == "length"


def test_completion_stream_rejects_multiple_prompts(client):
    response = client.post("/v1/completions", json={
        "prompt": ["a", "b"], "stream": True})
    assert response.status_code == 400


# --------------------------------------------------------------------------------------
# auth
# --------------------------------------------------------------------------------------


def test_api_key_required_when_configured(make_client):
    client = make_client(api_keys=["secret-key"])

    assert client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}]}).status_code == 401
    assert client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}],
    }, headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}],
    }, headers={"Authorization": "Bearer secret-key"}).status_code == 200

    # /health stays open so orchestrators can probe without credentials.
    assert client.get("/health").status_code == 200


def test_no_auth_required_by_default(client):
    assert client.get("/v1/models").status_code == 200
