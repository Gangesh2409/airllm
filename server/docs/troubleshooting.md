# Troubleshooting

Run modes and setup are in [running.md](running.md). Start with `airllm-server --doctor` (or `GET /health/platform` for a running container). It detects
most of what follows.

## The first request hangs for a very long time

**Expected.** AirLLM downloads the checkpoint and re-splits it into per-layer shards before the
first token. For a 70B model that is hundreds of gigabytes of I/O.

Confirm it is progress and not a hang:

```bash
curl -s localhost:8000/health        # "loaded_model": null means still loading
```

Server logs show the download and split. Use `--preload` so this happens at startup instead of
inside a user request, and `--layer-shards-path` to put the shards on a fast disk.

## Generation is extremely slow

Also expected, to a point — AirLLM re-reads every layer from disk for every token. Reference from
this project's CPU Docker image (Qwen2.5-0.5B, 4-core x86 container): ~6 s/token warm.

What actually helps:

1. **Faster disk.** NVMe versus SATA versus network storage is the single biggest lever.
2. **`--compression 4bit`** — roughly 3x faster, smaller shards. Needs `bitsandbytes` and CUDA.
3. **Confirm the GPU is really being used** — see the next section.
4. **A smaller model.** On CPU, stay in the 0.5B–3B range.

If your model already fits in VRAM and you want throughput, AirLLM is the wrong tool; use vLLM.

## My GPU is not being used

The usual cause is a CPU-only torch wheel, which fails silently.

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

- `2.5.0+cpu` / `None` / `False` → CPU-only wheel. Reinstall from the CUDA index:
  ```bash
  pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu129
  ```
- CUDA build but `is_available()` is `False` → driver problem. Check `nvidia-smi`. In Docker, you
  forgot `--gpus all`.

`--doctor` distinguishes these two cases explicitly.

## `ImportError` / `ModuleNotFoundError: airllm`

```bash
pip install airllm
```

On **macOS**, `airllm` imports `mlx` at import time, so Apple silicon also needs
`pip install mlx` — even to use the torch/MPS backend. On an **Intel Mac** this cannot be
satisfied at all (`mlx` is Apple-silicon-only), so use `--backend mock` locally or run the model in
Docker. See [platforms.md](platforms.md#intel-macs).

## `TypeError` about bfloat16 on macOS

torch supports bfloat16 on MPS only from macOS 14, and most checkpoints are bfloat16. The server
already defaults to float32 on macOS 13 and older; if you overrode `--dtype bfloat16`, remove it,
or use `--dtype float16` (faster, but fp16's narrower range can overflow to NaN on very deep
models).

## `400 context_length_exceeded`

Prompt plus `max_tokens` exceeds the model's context window. Shorten the prompt, lower
`max_tokens`, or raise `--max-context-len` if the model genuinely supports more than its config
declares.

## `400 unsupported_parameter`

The request used a parameter this stack cannot honour — commonly `tools`, `response_format`,
`logprobs`, `presence_penalty` or `frequency_penalty`. See the
[parameter table](usage.md#parameter-support).

Some frameworks (notably some LangChain configurations) always send `presence_penalty` and
`frequency_penalty`. Either clear them client-side, or run with `--lenient-params` to ignore them
with a log warning.

## `503 server_overloaded`

More than `--max-queue-size` requests are already waiting for the single generation slot.
Generation is deliberately single-flight: concurrent generations would double disk traffic and
peak VRAM while making everything slower.

Raise `--max-queue-size` to queue more (each waiter waits longer), lower it to shed load sooner, or
run more instances on separate machines/GPUs.

## `401 invalid_api_key`

`--api-key` is set and the request did not carry a matching `Authorization: Bearer <key>`. Note the
value is a comma-separated list, so multiple keys are allowed. `/health` and `/health/platform`
never require a key.

## Streaming arrives all at once

A proxy is buffering. The server sets `X-Accel-Buffering: no`, but set it explicitly:

- nginx: `proxy_buffering off;`
- Caddy: `flush_interval -1`
- Also raise read timeouts to an hour or more — a single generation can be long.

See [deployment.md](deployment.md#behind-a-reverse-proxy).

## `No space left on device`

Budget roughly **2x the model size**: the original checkpoint plus AirLLM's re-split copy.

- `--layer-shards-path /big/fast/disk` and `HF_HOME=/big/disk/huggingface`
- `AIRLLM_DELETE_ORIGINAL=true` drops the original after splitting (saves ~half; forces a
  re-download if you ever need it again)
- In Docker, make sure `/cache` is a mounted volume with room — not the container's writable layer

`--doctor` reports free space at the shard target.

## Windows: `FileNotFoundError` mid-download, or a doubled-size cache

Both are Windows path/link issues:

- **Long paths** — enable `LongPathsEnabled`, or keep the cache near a drive root (`D:\hf`).
- **Symlinks** — enable Developer Mode so `huggingface_hub` links rather than copies.

Full commands in [platforms.md](platforms.md#windows). `--doctor` tests the symlink case directly.

## The model produces garbage or NaNs

Almost always a dtype problem on deep models. Prefer bfloat16 (or float32) over float16: fp16's
range is too narrow for very deep networks and overflows to inf/NaN, which silently corrupts
output. Remove any `--dtype float16` override and let the platform default apply.

## Docker: container restarts re-download everything

`/cache` was not mounted. Both images keep the HF cache and layer shards there.

```bash
docker run -v airllm-cache:/cache ...
```

For a bind mount, make it writable by uid 10001:
`chown -R 10001:10001 /srv/airllm-cache`.

## Docker: container marked unhealthy during the first load

The healthcheck's `start-period` (180s CPU, 300s CUDA) can be shorter than a large model's first
load. Raise it, or use `--preload` together with an orchestrator startup probe that tolerates a
long boot — see the Kubernetes example in [deployment.md](deployment.md#kubernetes).

## Temperature seems to have no effect

You are on `--backend mlx`, where AirLLM's MLX path is greedy regardless: upstream's
`model_generate` accepts `temperature` but never passes it to its sampler. The server normally
returns a clear `400` for sampling requests on that backend; with `--lenient-params` it only warns.
Use `--backend torch --device mps` on Apple silicon for real sampling.

## How do I tell whether the server or the model is at fault?

Run the mock backend. If the behaviour disappears, it is the model/AirLLM layer; if it persists, it
is the HTTP layer.

```bash
airllm-server --backend mock
```
