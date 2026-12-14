# Using the API

For getting a server running in the first place, see [running.md](running.md).

The server implements the OpenAI REST surface, so any OpenAI-compatible client works by changing
`base_url`. This page covers the endpoints, the parameters that are and are not supported, and
worked examples in several clients.

## Contents

- [Endpoints](#endpoints)
- [Chat completions](#chat-completions)
- [Streaming](#streaming)
- [Legacy completions](#legacy-completions)
- [Models](#models)
- [Health](#health)
- [Parameter support](#parameter-support)
- [Errors](#errors)
- [Client examples](#client-examples)
- [Behaviour worth knowing](#behaviour-worth-knowing)

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/v1/chat/completions` | Chat, streaming and non-streaming |
| `POST` | `/v1/completions` | Legacy text completion (raw text in/out) |
| `GET` | `/v1/models` | List served models |
| `GET` | `/v1/models/{id}` | Retrieve one model |
| `GET` | `/health` | Liveness, loaded model, queue depth |
| `GET` | `/health/platform` | The `--doctor` preflight over HTTP |
| `GET` | `/docs` | Interactive OpenAPI documentation |

`/health` and `/health/platform` never require an API key, so orchestrators can probe them.

## Chat completions

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen2.5-7B-Instruct",
    "messages": [
      {"role": "system", "content": "You are concise."},
      {"role": "user", "content": "Name three primary colors."}
    ],
    "max_tokens": 40,
    "temperature": 0.7,
    "stop": ["\n\n"]
  }'
```

```json
{
  "id": "chatcmpl-ce7ceb68d27446e3b02e9f0f",
  "object": "chat.completion",
  "created": 1786189608,
  "model": "Qwen/Qwen2.5-7B-Instruct",
  "choices": [{
    "index": 0,
    "message": {"role": "assistant", "content": "Red, blue and yellow."},
    "finish_reason": "stop",
    "logprobs": null
  }],
  "usage": {"prompt_tokens": 34, "completion_tokens": 7, "total_tokens": 41},
  "system_fingerprint": "fp_28d082b74b4c"
}
```

`finish_reason` is `stop` when the model emitted an end-of-turn token or a stop sequence matched,
and `length` when `max_tokens` was reached.

Messages are rendered with the tokenizer's own chat template, so an instruct model gets exactly
the format it was tuned on. `content` may be a string or an array of `{"type": "text"}` parts.

## Streaming

Set `"stream": true` for Server-Sent Events. Chunks are `chat.completion.chunk` objects: a first
chunk carrying `delta.role`, then content deltas, then a final chunk with `finish_reason`, then
`data: [DONE]`.

```bash
curl -N -s http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Count to five"}],"stream":true}'
```

```
data: {"id":"chatcmpl-...","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}

data: {"id":"chatcmpl-...","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"One"}}]}

data: {"id":"chatcmpl-...","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: [DONE]
```

Add `"stream_options": {"include_usage": true}` for a final chunk with `usage` and an empty
`choices` array, matching OpenAI.

Streaming is genuinely incremental — each token is sent as it is produced, which matters here
because a token can take seconds. **Abandoning a stream aborts generation** within one token
rather than tying up the server for the full `max_tokens`.

## Legacy completions

Raw text in, raw text out, with no chat template. This is the natural endpoint for base
(non-instruct) checkpoints.

```bash
curl -s http://localhost:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "The three laws of robotics are", "max_tokens": 60, "echo": false}'
```

`prompt` accepts a string, an array of strings (batched), an array of token ids, or an array of
token-id arrays. `echo` prefixes the completion with the prompt. Streaming supports a single
prompt only.

## Models

```bash
curl -s http://localhost:8000/v1/models
```

The list contains `--served-model-name` (if set), the underlying model id, and anything in
`--extra-models`. Requesting a model that is not listed returns `404 model_not_found`.

Serving a model under a name your application already asks for is the quickest way to adopt this
server without touching application code:

```bash
airllm-server --model meta-llama/Llama-3.3-70B-Instruct --served-model-name gpt-4o
```

## Health

```bash
curl -s http://localhost:8000/health
```

```json
{
  "status": "ok",
  "backend": "torch",
  "configured_model": "Qwen/Qwen2.5-0.5B-Instruct",
  "served_model_name": "Qwen/Qwen2.5-0.5B-Instruct",
  "loaded_model": null,
  "compression": null,
  "configured_device": "auto",
  "device": "cpu",
  "queue_waiting": 0,
  "max_queue_size": 32
}
```

`"loaded_model": null` means no model has been loaded yet. If a first request seems to hang, this
is why: AirLLM is downloading and re-splitting the checkpoint. `queue_waiting` shows how many
requests are waiting for the single generation slot.

`configured_device` is what was asked for (`auto` unless you set `--device`), while `device` is what
is actually in use — the loaded backend's real device once a model is up. They differ in exactly the
case worth catching: the CUDA image sets `AIRLLM_DEVICE=cuda:0`, so reporting only the configured
value would claim a GPU that may not be present.

## Parameter support

**Supported:** `model`, `messages`, `max_tokens` / `max_completion_tokens`, `temperature`,
`top_p`, `n`, `stop`, `stream`, `stream_options.include_usage`, `seed`, `user`, plus accurate
`usage` and `system_fingerprint`. Unknown fields are ignored rather than rejected, because real
clients send fields this server has never heard of.

**Extensions** (not in OpenAI, exposed because transformers supports them natively):

| Parameter | Meaning |
| --- | --- |
| `top_k` | Top-k sampling |
| `min_p` | Minimum-probability sampling |
| `repetition_penalty` | The real repetition control on this stack |
| `chat_template_kwargs` | Forwarded to `tokenizer.apply_chat_template`, e.g. `{"enable_thinking": false}` for Qwen3 |

**Rejected with `400`** rather than accepted and silently ignored:

| Parameter | Why |
| --- | --- |
| `tools`, `functions`, `tool_choice` | No tool-call parsing; the model would just emit prose |
| `response_format` json_object / json_schema | No constrained decoding, so JSON cannot be guaranteed |
| `logprobs`, `top_logprobs` | Not plumbed through |
| `presence_penalty`, `frequency_penalty` | transformers has no equivalent — use `repetition_penalty` |
| `logit_bias`, `best_of` | Not implemented |
| Image or audio content parts | Text-only causal LMs here |

The reasoning: a client that asked for JSON-only output and received prose would fail much
further from the cause. A parameter set to `0` or `false` counts as unset, so clients that always
send `presence_penalty=0.0` are unaffected. If you would rather have unsupported parameters
ignored with a log warning, start with `--lenient-params`.

`temperature` defaults to `1.0`, matching OpenAI. Set `AIRLLM_DEFAULT_TEMPERATURE=0` to make
omitted-temperature requests greedy instead.

## Errors

Errors use OpenAI's envelope, so SDK exception classes map correctly:

```json
{"error": {"message": "The model 'gpt-5' does not exist. Available models: ...",
           "type": "invalid_request_error", "param": "model", "code": "model_not_found"}}
```

| Status | `code` | Cause |
| --- | --- | --- |
| 400 | `context_length_exceeded` | Prompt + `max_tokens` exceeds the context window |
| 400 | `unsupported_parameter` | See the table above |
| 401 | `invalid_api_key` | `--api-key` is set and the header did not match |
| 404 | `model_not_found` | Model not in `/v1/models` |
| 503 | `server_overloaded` | More than `--max-queue-size` requests already waiting |

Context overflow is a rejection, not a silent truncation of your prompt.

## Client examples

**OpenAI Python SDK**

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")

for chunk in client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=[{"role": "user", "content": "Explain layer streaming briefly."}],
    max_tokens=120, stream=True,
):
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

**OpenAI Node SDK**

```javascript
import OpenAI from "openai";

const client = new OpenAI({ baseURL: "http://localhost:8000/v1", apiKey: "not-needed" });
const stream = await client.chat.completions.create({
  model: "Qwen/Qwen2.5-7B-Instruct",
  messages: [{ role: "user", content: "Hello" }],
  stream: true,
});
for await (const chunk of stream) process.stdout.write(chunk.choices[0]?.delta?.content ?? "");
```

**LangChain**

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(base_url="http://localhost:8000/v1", api_key="not-needed",
                 model="Qwen/Qwen2.5-7B-Instruct", max_tokens=256)
print(llm.invoke("Why is the sky blue?").content)
```

Note that some frameworks set `presence_penalty` or `frequency_penalty` by default. If you hit a
400 for those, either clear them in the client or run the server with `--lenient-params`.

**Anything expecting OpenAI** — Open WebUI, Continue, Aider, LibreChat and similar all work: point
them at `http://localhost:8000/v1` and use `--served-model-name` to expose whatever model name
they expect.

## Behaviour worth knowing

- **Generation is single-flight.** AirLLM re-reads every layer per token, so concurrent
  generations would double disk traffic and peak VRAM while making both slower. Requests queue
  for one slot; past `--max-queue-size` waiters the server returns `503`. Expect latency under
  concurrency, not parallel throughput.
- **Stop sequences never leak.** Output is emitted eagerly, but the longest suffix that could
  still grow into a stop string is held back, so a stop string split across chunks (`"</"` +
  `"s>"`) is caught and never reaches the client.
- **`max_tokens` defaults to 256**, not the context window, because a runaway request is expensive
  here. Raise it with `--default-max-tokens`, or cap clients with `--max-max-tokens`.
- **One model is resident at a time.** Requesting a different model from `--extra-models` evicts
  the current one, which is expensive. Prefer one model per server process.
- **Turn-ending tokens are honoured.** EOS ids from both the tokenizer and `generation_config` are
  merged, so template markers like Llama 3's `<|eot_id|>` and Qwen's `<|im_end|>` end a turn
  properly.
- **Base models without a chat template** fall back to a generic `Role: content` prompt. It works,
  but it is not equivalent to a tuned model's real format — prefer instruct checkpoints for
  `/v1/chat/completions`, or use `/v1/completions` for base models.
