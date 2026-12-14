# Configuration

Every setting is an `AIRLLM_*` environment variable with a matching CLI flag. **Flags win over
environment variables.** `airllm-server --help` lists the flags; this page is the full reference.

## Model

| Variable | Flag | Default | Notes |
| --- | --- | --- | --- |
| `AIRLLM_MODEL` | `--model` | `Qwen/Qwen2.5-7B-Instruct` | HuggingFace repo id or local checkpoint path |
| `AIRLLM_SERVED_MODEL_NAME` | `--served-model-name` | = `AIRLLM_MODEL` | Name clients see in `/v1/models`. Set it to a name your app already requests (e.g. `gpt-4o-mini`) to adopt this server without code changes |
| `AIRLLM_EXTRA_MODELS` | `--extra-models` | — | Comma-separated extra models clients may request. Loaded on demand, **one at a time** — switching evicts the current model |
| `AIRLLM_HF_TOKEN` / `HF_TOKEN` | `--hf-token` | — | Required for gated repos such as `meta-llama/*` |
| `AIRLLM_TRUST_REMOTE_CODE` | — | `true` | Allow a checkpoint's own modelling code |

## Backend and hardware

| Variable | Flag | Default | Notes |
| --- | --- | --- | --- |
| `AIRLLM_BACKEND` | `--backend` | `auto` | `auto`, `torch`, `mlx`, `mock` |
| `AIRLLM_DEVICE` | `--device` | auto-detected | `cuda:0`, `mps`, `cpu` |
| `AIRLLM_DTYPE` | `--dtype` | per-device default | `float32`, `float16`, `bfloat16` |
| `AIRLLM_COMPRESSION` | `--compression` | — | `4bit` or `8bit`. ~3x faster and smaller shards. Needs `bitsandbytes`; CUDA only |
| `AIRLLM_LAYER_SHARDS_PATH` | `--layer-shards-path` | next to the HF cache | Where AirLLM writes per-layer shards. **Put this on your fastest disk** |
| `AIRLLM_PREFETCHING` | `--no-prefetching` | `true` | Overlap the next layer's disk read with the current layer's compute |
| `AIRLLM_PROFILING` | `--profiling` | `false` | Log AirLLM layer timings |
| `AIRLLM_DELETE_ORIGINAL` | — | `false` | Delete the original checkpoint after splitting. Saves ~half the disk, forces a re-download later |

`auto` resolves to: `torch` where torch is installed; `mlx` on macOS when `mlx` is present; and it
raises a clear, actionable error when nothing usable is available. Defaults for dtype:

| Device | Default dtype | Why |
| --- | --- | --- |
| `cuda:*` | checkpoint's own (usually bfloat16) | Fast and correct |
| `cpu` | `float32` | fp16 matmul is unimplemented or pathologically slow on CPU |
| `mps`, macOS 14+ | checkpoint's own | bfloat16 is supported from macOS 14 |
| `mps`, macOS ≤ 13 | `float32` | torch has no bfloat16 on MPS there |

## Limits

| Variable | Flag | Default | Notes |
| --- | --- | --- | --- |
| `AIRLLM_MAX_CONTEXT_LEN` | `--max-context-len` | model's `max_position_embeddings` | Override the context window |
| `AIRLLM_DEFAULT_MAX_TOKENS` | `--default-max-tokens` | `256` | Used when a request omits `max_tokens`. Deliberately not the whole context window — tokens are expensive here |
| `AIRLLM_MAX_MAX_TOKENS` | `--max-max-tokens` | — | Hard ceiling per request, whatever the client asks |
| `AIRLLM_MAX_QUEUE_SIZE` | — | `32` | Requests allowed to wait for the single generation slot before returning `503` |
| `AIRLLM_DEFAULT_TEMPERATURE` | — | `1.0` | Temperature when the request omits it. `1.0` matches OpenAI; `0.0` makes omitted-temperature requests greedy |
| `AIRLLM_STRICT_PARAMS` | `--lenient-params` | `true` | Reject unsupported OpenAI params with `400`. `--lenient-params` ignores them with a log warning instead |

Prompt + `max_tokens` exceeding the context window is a `400 context_length_exceeded`, never a
silent truncation.

## Server

| Variable | Flag | Default | Notes |
| --- | --- | --- | --- |
| `AIRLLM_HOST` | `--host` | `0.0.0.0` | Use `127.0.0.1` when a reverse proxy fronts it |
| `AIRLLM_PORT` | `--port` | `8000` | |
| `AIRLLM_API_KEY` | `--api-key` | — | Comma-separated keys. When set, requests need `Authorization: Bearer <key>`. `/health` and `/health/platform` stay open |
| `AIRLLM_CORS_ORIGINS` | — | `*` | Comma-separated allowed origins |
| `AIRLLM_PRELOAD` | `--preload` | `false` | Load the model at startup rather than on the first request |
| — | `--log-level` | `info` | `critical`…`debug` |
| — | `--reload` | off | uvicorn auto-reload, development only |
| — | `--doctor` | — | Run the environment preflight and exit |

## Mock backend

Only meaningful with `AIRLLM_BACKEND=mock`.

| Variable | Default | Notes |
| --- | --- | --- |
| `AIRLLM_MOCK_RESPONSE` | a canned sentence | Text the mock backend replies with |
| `AIRLLM_MOCK_DELAY_MS` | `0` | Per-token delay, for exercising streaming and client disconnects |

## Related HuggingFace variables

Read by `huggingface_hub`, not by this server, but they matter:

| Variable | Notes |
| --- | --- |
| `HF_HOME` | Root of the HuggingFace cache. Point it at a large, fast disk |
| `HF_TOKEN` | Used if `AIRLLM_HF_TOKEN` is unset |
| `HF_HUB_OFFLINE=1` | Use only already-cached files |
| `HF_HUB_DISABLE_SYMLINKS_WARNING=1` | Silence the Windows symlink warning |

## Worked examples

**Large model on a small GPU, production**

```bash
airllm-server \
  --model meta-llama/Llama-3.3-70B-Instruct \
  --served-model-name gpt-4o \
  --hf-token "$HF_TOKEN" \
  --layer-shards-path /nvme/airllm-shards \
  --compression 4bit \
  --max-max-tokens 512 \
  --max-queue-size 8 \
  --api-key "$API_KEY" \
  --preload
```

**CPU-only, small model**

```bash
airllm-server --model Qwen/Qwen2.5-0.5B-Instruct --device cpu --default-max-tokens 128
```

**Apple silicon**

```bash
airllm-server --model Qwen/Qwen2.5-7B-Instruct --backend torch --device mps
```

**Client development, no model**

```bash
airllm-server --backend mock --served-model-name gpt-4o-mini
```

**Tolerating a framework that always sends `presence_penalty`**

```bash
airllm-server --model Qwen/Qwen2.5-7B-Instruct --lenient-params
```
