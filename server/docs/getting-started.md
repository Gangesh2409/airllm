# Getting started

This walks from a clean machine to a working OpenAI-compatible endpoint. Pick the section for
your platform, then continue to [First request](#first-request).

If you only want to wire up a client and do not care about real model output yet, jump to
[Run without any model](#run-without-any-model) — it takes about ten seconds and needs no GPU,
no torch and no download.

## Contents

- [Install the server](#install-the-server)
- [Platform setup](#platform-setup) — [Linux/CUDA](#linux-with-an-nvidia-gpu), [Windows CPU](#windows-cpu-only), [Windows NVIDIA](#windows-with-an-nvidia-gpu), [macOS](#macos)
- [Check your setup](#check-your-setup)
- [First request](#first-request)
- [Run without any model](#run-without-any-model)
- [Choosing a model](#choosing-a-model)
- [What to expect on speed](#what-to-expect-on-speed)

## Install the server

Python 3.9 or newer.

```bash
git clone <this-repo> airllm-server && cd airllm-server
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -e .
```

That installs the server itself (FastAPI, uvicorn, pydantic) but deliberately **not** the
inference stack, because the right torch build depends on your hardware. That is the next step.

## Platform setup

### Linux with an NVIDIA GPU

The best-supported configuration, and the only one where AirLLM's headline claims (70B on 4GB)
apply directly.

```bash
pip install airllm                 # pulls a CUDA-enabled torch on Linux
pip install bitsandbytes           # optional: enables --compression 4bit (~3x faster)
```

Confirm the driver is visible with `nvidia-smi`, then run `airllm-server --doctor`.

### Windows, CPU only

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install airllm
```

Two Windows-specific settings are worth doing now; both are explained in
[platforms.md](platforms.md#windows):

```powershell
# Allow paths longer than 260 characters (HuggingFace cache paths get long). Admin PowerShell:
New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" `
  -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force

# Then enable Developer Mode (Settings > System > For developers) so huggingface_hub can use
# symlinks instead of copying every file, which otherwise doubles disk use.
```

CPU inference works, but see [speed](#what-to-expect-on-speed) before choosing a model size.

### Windows with an NVIDIA GPU

The one mistake that matters: **`pip install torch` on Windows gives you a CPU-only wheel.** You
must install from the CUDA index, or the GPU is silently never used.

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu129
pip install airllm
pip install bitsandbytes        # optional, for --compression
```

Then verify torch actually sees the GPU — `airllm-server --doctor` reports this explicitly, and
warns when torch is a CPU-only build on a machine that has a GPU.

Apply the long-paths and Developer Mode settings from the CPU section too.

WSL2 is a good alternative: install inside Ubuntu-on-WSL2 and follow the Linux instructions. GPU
passthrough works with a current NVIDIA driver on the Windows side.

### macOS

**Apple silicon (M1/M2/M3/M4):**

```bash
pip install airllm
pip install mlx        # required: airllm imports mlx at import time on macOS
```

`mlx` is not optional on macOS even if you intend to use the torch/MPS backend — the `airllm`
package imports it at import time, so without it `import airllm` fails outright.

Then pick a backend:

- `--backend torch --device mps` — recommended. Any architecture transformers supports, real
  sampling, real streaming.
- `--backend mlx` — AirLLM's MLX path. Llama-family only, and **always greedy**: upstream's
  `model_generate` never forwards its `temperature` argument.

On macOS 13 or older, torch has no bfloat16 on MPS, so the server defaults to float32
(correct, roughly 2x the memory). macOS 14+ keeps the checkpoint's bfloat16. `--doctor` tells you
which applies.

**Intel Macs:** `mlx` has no Intel build, and because `airllm` imports it on macOS, **neither
AirLLM backend can run on an Intel Mac.** Use `--backend mock` for local API development and run
the real model on a Linux/CUDA machine or in Docker. This is an upstream AirLLM constraint, not a
limitation of this server.

## Check your setup

Before waiting on a multi-gigabyte download, run the preflight:

```bash
airllm-server --doctor
```

It reports platform, torch version, whether CUDA/MPS is really usable, whether `airllm` imports,
optional extras, free disk space where the layer shards will go, and which backend and dtype will
be selected. It exits non-zero if something is genuinely blocking. Real output from a CPU
container:

```
[ ok ] platform          Linux 6.4.16-linuxkit (x86_64), Python 3.11.15
[ ok ] torch             2.13.0+cpu
[warn] cuda              torch is a CPU-only build
[ ok ] airllm            installed and importable
[warn] disk space        30 GB free at /cache/shards
[ ok ] selected device   cpu (dtype: float32)
[ ok ] selected backend  torch
```

The same report is available over HTTP at `GET /health/platform`, which is useful for a container
you cannot easily shell into.

## First request

Start the server. Begin with a small model to confirm the plumbing before committing to a 70B
download:

```bash
airllm-server --model Qwen/Qwen2.5-0.5B-Instruct
```

The **first** request to any new model is slow — AirLLM downloads the checkpoint and re-splits it
into per-layer shards before generating. `GET /health` shows `"loaded_model": null` until that
finishes, which is the answer to "is it hung?". Use `--preload` to pay that cost at startup.

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":12}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
print(client.chat.completions.create(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    messages=[{"role": "user", "content": "What is the capital of France?"}],
    max_tokens=12,
).choices[0].message.content)
```

`api_key` is required by the OpenAI SDK but ignored by default; set `--api-key` to enforce one.

Next: [running.md](running.md) for every other way to run it (conda/uv/pipx, CPU-only, GPU,
Docker, Windows, WSL2), [usage.md](usage.md) for the full API, or
[deployment.md](deployment.md) for production deployment.

## Run without any model

The `mock` backend streams a canned reply. No weights, no torch, no GPU — it exists so you can
wire up and test a client (or a whole deployment) before committing to a download.

```bash
airllm-server --backend mock --served-model-name gpt-4o-mini
```

Every endpoint behaves normally: streaming, usage accounting, stop sequences, errors, auth. It is
also how this project's own test suite covers the HTTP surface on machines that cannot run AirLLM
at all.

## Choosing a model

AirLLM streams layers from disk per token, so **VRAM stops being the limit and disk speed and
size become the limit.** Budget roughly 2x the model size on disk: the original checkpoint plus
AirLLM's re-split per-layer copy. `--delete-original` drops the original after splitting.

| Model | Disk (bf16) | Reasonable on |
| --- | --- | --- |
| Qwen/Qwen2.5-0.5B-Instruct | ~2 GB | anything, including CPU — good first test |
| Qwen/Qwen2.5-7B-Instruct | ~30 GB | any GPU; slow but usable on CPU |
| meta-llama/Llama-3.1-8B-Instruct | ~32 GB | any GPU (gated: needs `--hf-token`) |
| meta-llama/Llama-3.3-70B-Instruct | ~280 GB | 4GB+ GPU, fast NVMe |

Gated repositories need a token: `--hf-token hf_...` or `HF_TOKEN=...`.

## What to expect on speed

Measured on this project's CPU Docker image, Qwen2.5-0.5B-Instruct, 4-core x86 container:

| | Time |
| --- | --- |
| First request (download + re-split + generate) | ~3 min |
| Warm generation | ~6 s per token |

That is not a bug — it is the trade AirLLM makes. It reads every layer's weights from disk for
every token, which is exactly why a 70B model fits on a 4GB card. A GPU with fast NVMe is far
quicker than this CPU container, and `--compression 4bit` is roughly 3x faster again, but the
shape stays the same: seconds per token, not tokens per second.

If your model already fits in VRAM and you want throughput, use vLLM instead. Use AirLLM when the
model does **not** fit.
