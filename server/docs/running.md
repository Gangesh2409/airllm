# How to run it

Every way to start this server, from a throwaway local test to a container on a GPU box. Pick the
row that matches you and jump straight to it.

| I want to… | Go to |
| --- | --- |
| Try it without downloading a model | [No model at all](#no-model-at-all) |
| Run it in a virtual environment (recommended locally) | [venv](#option-1-venv-standard-library) · [conda](#option-2-conda-or-mamba) · [uv](#option-3-uv) · [pipx](#option-4-pipx) |
| Run on CPU only, no GPU | [CPU only](#cpu-only) |
| Use my NVIDIA GPU | [NVIDIA GPU](#nvidia-gpu) |
| Use my Apple-silicon Mac | [Apple silicon](#apple-silicon-mac) |
| Run in a container | [Docker](#docker) |
| Use Docker Compose | [Docker Compose](#docker-compose) |
| Run on Windows | [Windows](#windows) |
| Keep it running as a service | [As a background service](#as-a-background-service) |
| Understand why it's slow | [Speed](#what-to-expect-on-speed) |

Whatever you choose, `airllm-server --doctor` reports what your machine can actually do before you
wait on a download. Run it first.

## Contents

- [Install: choose an environment](#install-choose-an-environment)
- [Run modes](#run-modes) — [no model](#no-model-at-all), [CPU](#cpu-only), [NVIDIA](#nvidia-gpu), [Apple silicon](#apple-silicon-mac)
- [Docker](#docker) · [Docker Compose](#docker-compose)
- [Windows](#windows) · [WSL2](#wsl2)
- [As a background service](#as-a-background-service)
- [Verifying it works](#verifying-it-works)
- [Common flags](#common-flags-for-any-run-mode)
- [Speed](#what-to-expect-on-speed)

---

# Install: choose an environment

The server itself is small (FastAPI, uvicorn, pydantic). The **inference stack is installed
separately**, because the correct torch build depends on your hardware — that is the one decision
that matters, and it is covered in [run modes](#run-modes) below.

Use an isolated environment. torch and its CUDA libraries are large and version-sensitive;
installing them into your system Python tends to break other things.

## Option 1: venv (standard library)

No extra tooling, works everywhere. This is the recommended default.

**macOS / Linux**

```bash
git clone <this-repo> airllm-server && cd airllm-server
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

**Windows (PowerShell)**

```powershell
git clone <this-repo> airllm-server; cd airllm-server
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -e .
```

If PowerShell refuses to run the activation script, allow it for your user once:
`Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`.

**Windows (cmd.exe):** `.venv\Scripts\activate.bat`

You will know it worked when your prompt shows `(.venv)` and `which airllm-server`
(`where airllm-server` on Windows) points inside `.venv`.

To leave the environment: `deactivate`. Every later command on this page assumes the environment is
active; if you would rather not activate it, call the binary by path
(`.venv/bin/airllm-server`, or `.venv\Scripts\airllm-server.exe`).

## Option 2: conda or mamba

Useful if you already manage CUDA toolkits with conda.

```bash
conda create -n airllm python=3.11 -y
conda activate airllm
pip install -e .
```

Install torch with `pip` (as in the run modes below) rather than `conda install pytorch` — the
PyTorch channel lags the wheels, and mixing the two is a common source of broken CUDA setups.

## Option 3: uv

Fastest option if you use [uv](https://docs.astral.sh/uv/); large torch wheels resolve noticeably
quicker.

```bash
uv venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
uv pip install -e .
```

Substitute `uv pip install` for `pip install` in any command on this page.

## Option 4: pipx

For running the server as a tool without managing an environment yourself. You still need to inject
the inference stack into the same environment:

```bash
pipx install .
pipx inject airllm-openai-server airllm            # plus a torch build, see run modes
```

`pipx` is a good fit for a CPU or Apple-silicon setup; for CUDA, prefer a venv so you can control
exactly which torch wheel is installed.

## Option 5: no environment at all

Docker. The image carries its own Python, torch and airllm, so nothing touches your machine's
Python. Skip to [Docker](#docker).

---

# Run modes

## No model at all

The `mock` backend streams a canned reply. No weights, no torch, no GPU, no download — it exists so
you can wire up a client, test a deployment, or check the API surface in seconds.

```bash
airllm-server --backend mock
```

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"hi"}]}'
```

Everything behaves normally: streaming, `usage`, stop sequences, errors, auth. Add
`--served-model-name gpt-4o-mini` to answer to whatever model name your application already
requests, and `AIRLLM_MOCK_DELAY_MS=50` to simulate slow token-by-token output.

This is also the right way to isolate a problem: if a bug disappears under `--backend mock`, it is
in the model/AirLLM layer, not the HTTP layer.

## CPU only

Works on any platform, needs no GPU. Genuinely useful for testing and small models — but read
[speed](#what-to-expect-on-speed) before picking a model size.

**1. Install a CPU-only torch.** This is smaller (~200 MB versus several GB) and avoids pulling
CUDA libraries you cannot use:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install airllm
```

**2. Run, pinning the device to CPU:**

```bash
airllm-server --model Qwen/Qwen2.5-0.5B-Instruct --device cpu --default-max-tokens 128
```

`--device cpu` is worth being explicit about: without it the server auto-detects, and on a Mac it
would pick Metal (MPS) instead.

Notes specific to CPU:

- The server forces **float32** on CPU. float16 matmuls are unimplemented or pathologically slow
  there, and AirLLM would otherwise inherit the checkpoint's half precision.
- **Stay small.** 0.5B–3B models are reasonable; a 70B on CPU is minutes per token.
- `--compression` does **not** work on CPU — it needs `bitsandbytes` and CUDA.
- Lower `--default-max-tokens` so an unbounded request cannot run for an hour.

## NVIDIA GPU

This is the configuration AirLLM exists for: the model does **not** need to fit in VRAM, because
one layer is streamed onto the card at a time. A 4 GB card can serve a 70B model, given the disk
for the shards.

**1. Check the driver.** `nvidia-smi` must work and report a CUDA version. If it does not, install
the NVIDIA driver first — nothing below will help until it does.

**2. Install torch matching your driver's CUDA version.**

On **Linux**, `pip install airllm` already pulls a CUDA-enabled torch:

```bash
pip install airllm
pip install bitsandbytes        # optional: enables --compression, ~3x faster
```

On **Windows**, the default PyPI wheel is CPU-only and must be replaced explicitly — this is the
single most common mistake:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu129
pip install airllm
pip install bitsandbytes        # optional; recent versions have Windows wheels
```

Use the index that matches `nvidia-smi`: `cu129` for CUDA 12.9, `cu126` for 12.6.

**3. Confirm torch really sees the GPU** — before waiting on a large download:

```bash
airllm-server --doctor
```

Look for `[ ok ] cuda   available (torch built with CUDA ...), 1 device(s): ...`. If it says
`torch is a CPU-only build`, step 2 did not take effect. If it says `torch has CUDA support but no
device is visible`, the driver is the problem.

**4. Run:**

```bash
airllm-server \
  --model meta-llama/Llama-3.3-70B-Instruct \
  --hf-token "$HF_TOKEN" \
  --device cuda:0 \
  --layer-shards-path /nvme/airllm-shards \
  --compression 4bit \
  --preload
```

What each of those buys you:

- `--device cuda:0` — pick a specific GPU on a multi-GPU box (AirLLM uses one).
- `--layer-shards-path` — **the main performance lever.** Every token re-reads the shards, so put
  them on your fastest NVMe.
- `--compression 4bit` — roughly 3x faster and smaller shards; needs `bitsandbytes`.
- `--preload` — load at startup instead of inside the first user request.
- `--hf-token` — required for gated repos such as `meta-llama/*`.

## Apple silicon Mac

```bash
pip install airllm
pip install mlx           # required: airllm imports mlx at import time on macOS
airllm-server --model Qwen/Qwen2.5-7B-Instruct --backend torch --device mps
```

`mlx` is **not optional on macOS**, even when using the torch/MPS backend — the `airllm` package
imports it at import time, so `import airllm` fails outright without it.

Two backends are available; prefer `torch`:

| | `--backend torch --device mps` | `--backend mlx` |
| --- | --- | --- |
| Architectures | Anything transformers supports | Llama family only |
| Sampling | Full (temperature, top_p, top_k) | **Greedy only** (upstream never forwards `temperature`) |
| Recommended | Yes | Only if you specifically want MLX |

On macOS 13 or older, torch has no bfloat16 on MPS, so the server defaults to float32 — correct,
but roughly twice the memory. macOS 14+ keeps the checkpoint's bfloat16. `--doctor` says which
applies.

Apple silicon uses unified memory, so "GPU memory" is system RAM. AirLLM holds only a layer or two
at a time, which is what makes large models feasible; disk for the shards remains the binding
constraint.

**Intel Macs cannot run AirLLM at all** — `mlx` is Apple-silicon-only, and `airllm` imports it on
macOS, so the package cannot be imported even for the torch path. Use
[`--backend mock`](#no-model-at-all) locally, or [Docker](#docker), which is Linux inside. See
[platforms.md](platforms.md#intel-macs).

---

# Docker

Nothing installed on your machine, and the only option on hosts that cannot run AirLLM natively
(such as an Intel Mac). Two images: CPU-only and CUDA.

**Always mount a volume at `/cache`.** Both images keep the HuggingFace cache *and* AirLLM's
re-split layer shards there. Without it, every container restart re-downloads and re-splits the
entire checkpoint.

## CPU image

```bash
docker build -f docker/Dockerfile -t airllm-server:cpu .

docker run -d --name airllm -p 8000:8000 \
  -v airllm-cache:/cache \
  -e AIRLLM_MODEL=Qwen/Qwen2.5-0.5B-Instruct \
  airllm-server:cpu
```

1.4 GB image. Works on Linux, macOS and Windows hosts.

## CUDA image

Requires the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
on the host, and `--gpus all` at run time.

```bash
docker build -f docker/Dockerfile.cuda -t airllm-server:cuda .

docker run -d --name airllm -p 8000:8000 --gpus all \
  -v airllm-cache:/cache \
  -e AIRLLM_MODEL=meta-llama/Llama-3.3-70B-Instruct \
  -e HF_TOKEN=hf_... \
  -e AIRLLM_COMPRESSION=4bit \
  airllm-server:cuda
```

11.8 GB image — torch's CUDA wheels bundle the NVIDIA runtime libraries as pip packages.

**If you forget `--gpus all`,** the container starts and `/health` answers, but the first request
fails with a clear error (`Found no NVIDIA driver on your system`) rather than silently running on
CPU, because the image sets `AIRLLM_DEVICE=cuda:0`. To use the CUDA image on CPU deliberately, add
`-e AIRLLM_DEVICE=cpu`.

## Mock in Docker

Verifies ports, routing, auth and TLS termination in seconds, with no download:

```bash
docker run --rm -p 8000:8000 -e AIRLLM_BACKEND=mock airllm-server:cpu
```

## Docker essentials

**Configuration** is by `-e` environment variable (see [configuration.md](configuration.md)) or by
appending CLI flags, which override:

```bash
docker run --rm -p 8000:8000 -v airllm-cache:/cache airllm-server:cpu \
  --model Qwen/Qwen2.5-0.5B-Instruct --device cpu --preload
```

**A bind mount instead of a named volume** must be writable by the image's unprivileged user
(uid 10001):

```bash
mkdir -p /srv/airllm-cache && sudo chown -R 10001:10001 /srv/airllm-cache
docker run -v /srv/airllm-cache:/cache ...
```

**Logs and diagnostics:**

```bash
docker logs -f airllm                               # progress of the download/split
docker exec airllm airllm-server --doctor           # preflight from inside the container
curl localhost:8000/health/platform                 # the same, over HTTP
docker inspect -f '{{.State.Health.Status}}' airllm # healthcheck state
```

Both images carry a `HEALTHCHECK` with a long `start-period` (180 s CPU, 300 s CUDA) so a slow
first model load does not mark the container unhealthy. A very large model may still exceed it —
use `--preload` and, on an orchestrator, a startup probe that tolerates a long boot.

## Docker Compose

```bash
docker compose -f docker/docker-compose.yml up airllm-cpu      # CPU
docker compose -f docker/docker-compose.yml up airllm-cuda     # NVIDIA GPU
docker compose -f docker/docker-compose.yml up airllm-mock     # no weights, API only
```

Override with environment variables, or an `.env` file next to the compose file:

```bash
AIRLLM_MODEL=Qwen/Qwen2.5-7B-Instruct \
AIRLLM_SERVED_MODEL_NAME=gpt-4o-mini \
AIRLLM_API_KEY=super-secret \
docker compose -f docker/docker-compose.yml up airllm-cpu
```

The `airllm-cuda` service uses the modern `deploy.resources.reservations.devices` GPU syntax; on
older Compose versions replace that block with `runtime: nvidia`. All three services share one
`airllm-cache` volume.

---

# Windows

Windows works. Three platform-specific issues are silent by default, so handle them up front —
full detail in [platforms.md](platforms.md#windows).

1. **`pip install torch` gives a CPU-only wheel.** On a GPU machine you must install from the CUDA
   index (see [NVIDIA GPU](#nvidia-gpu)). Nothing errors if you get this wrong; the GPU is simply
   never used. `--doctor` reports it.
2. **Enable long paths.** HuggingFace cache paths exceed the legacy 260-character limit and cause
   confusing `FileNotFoundError`s mid-download. In an Administrator PowerShell:
   ```powershell
   New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" `
     -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force
   ```
   Or keep paths short: `$env:HF_HOME = "D:\hf"`.
3. **Enable Developer Mode** (Settings → System → For developers) so `huggingface_hub` can use
   symlinks instead of copying every file, which otherwise roughly doubles disk use.

Also note: PowerShell sets environment variables with `$env:NAME = "value"`, not `export` — or just
use the CLI flags, which behave identically on every platform. Consider excluding the cache and
shards directories from antivirus scanning, which otherwise slows the per-token layer reads.

```powershell
$env:HF_HOME = "D:\hf"
airllm-server --model Qwen/Qwen2.5-7B-Instruct --device cuda:0 --layer-shards-path D:\shards
```

## WSL2

Often the smoothest route on Windows: you get the Linux instructions and avoid all three issues
above. Install Ubuntu on WSL2, then follow [venv](#option-1-venv-standard-library) plus
[NVIDIA GPU](#nvidia-gpu) or [CPU only](#cpu-only). GPU passthrough works with a current NVIDIA
driver installed on the **Windows** side — do not install a driver inside WSL.

Keep the model cache on the Linux filesystem (`~/.cache/huggingface`), not on `/mnt/c/...`.
Cross-filesystem access is much slower, and per-token layer reads make that painful.

---

# As a background service

For a long-running deployment — systemd unit, Windows service via NSSM, Kubernetes manifest, and
reverse-proxy configuration (streaming needs buffering off) — see
[deployment.md](deployment.md#systemd-bare-metal).

One rule worth repeating here: **run exactly one worker.** Never pass `--workers N` to uvicorn.
Each worker would load its own copy of the model and contend for the same disk. Concurrency is
handled inside the process by a single generation slot; scale with separate machines or GPUs.

---

# Verifying it works

Whatever mode you chose, these four checks tell you where you stand:

```bash
# 1. Is the environment sane? (run before any download)
airllm-server --doctor

# 2. Is the server up, and has a model loaded yet?
curl -s localhost:8000/health

# 3. What model names does it answer to?
curl -s localhost:8000/v1/models

# 4. Does generation work?
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hello"}],"max_tokens":10}'
```

`"loaded_model": null` in step 2 means no model has been loaded yet. **If a first request seems to
hang, this is why**: AirLLM is downloading the checkpoint and re-splitting it into per-layer
shards. Watch the logs; use `--preload` to move that cost to startup.

Then point any OpenAI client at it:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
print(client.chat.completions.create(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    messages=[{"role": "user", "content": "Why is the sky blue?"}],
).choices[0].message.content)
```

More clients and the full API in [usage.md](usage.md).

---

# Common flags for any run mode

| Flag | Why you would use it |
| --- | --- |
| `--model` | HuggingFace repo id or local checkpoint path |
| `--served-model-name gpt-4o` | Answer to a name your app already requests — adopt this server with no code change |
| `--device cpu` \| `cuda:0` \| `mps` | Pin the device instead of auto-detecting |
| `--layer-shards-path /nvme/shards` | Put the shards on your fastest disk; biggest speed lever |
| `--compression 4bit` | ~3x faster (needs `bitsandbytes`, CUDA only) |
| `--preload` | Load at startup, not inside the first request |
| `--default-max-tokens 128` | Cap the cost of requests that omit `max_tokens` |
| `--max-max-tokens 512` | Hard ceiling no client can exceed |
| `--api-key secret` | Require `Authorization: Bearer secret` |
| `--hf-token hf_...` | Gated repos (`meta-llama/*`) |
| `--port 8080` | Change the port |
| `--host 127.0.0.1` | Bind to localhost only, behind a proxy |
| `--lenient-params` | Ignore unsupported OpenAI params instead of returning 400 |
| `--log-level debug` | More detail while diagnosing |
| `--doctor` | Environment preflight, then exit |

Every flag has an `AIRLLM_*` environment variable equivalent, which is how you configure the Docker
images. Full reference: [configuration.md](configuration.md).

---

# What to expect on speed

AirLLM reads **every layer's weights from disk for every token**. That is precisely what lets a 70B
model run on a 4 GB card, and it means throughput is seconds per token, not tokens per second.

Measured on the CPU Docker image in this repository (Qwen2.5-0.5B-Instruct, 4-core x86 container):

| | Time |
| --- | --- |
| First request (download + re-split + generate) | ~3 min |
| Warm generation | ~6 s per token |

Treat that as a floor for how CPU-only feels. A GPU with fast NVMe is considerably better, and
`--compression 4bit` is roughly 3x faster again, but the shape stays the same.

Consequences worth planning around:

- **Generation is single-flight.** Concurrent requests queue for one slot rather than running in
  parallel; past `--max-queue-size` waiters the server returns `503`. N users means N-times the
  latency, not N-times the throughput.
- **Disk speed and size are the constraints**, not VRAM. Budget roughly 2x the model size —
  original checkpoint plus AirLLM's re-split copy. `--delete-original` drops the original.
- **`max_tokens` defaults to 256**, not the context window, because tokens are expensive here.

If your model already fits in VRAM and you want throughput, use vLLM. Use this when it does not
fit.
