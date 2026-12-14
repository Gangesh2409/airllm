# Platform notes

What differs per platform, and the failure modes specific to each. For the commands to actually
start the server in each configuration, see [running.md](running.md). Run `airllm-server --doctor`
first — it detects most of what is described here.

## Summary

| Platform | Backend | Status | Key requirement |
| --- | --- | --- | --- |
| Linux + NVIDIA | `torch` (cuda) | Best supported | CUDA torch wheel + driver |
| Linux CPU | `torch` (cpu) | Works, slow | — |
| Windows + NVIDIA | `torch` (cuda) | Works | **Install torch from the CUDA index** |
| Windows CPU | `torch` (cpu) | Works, slow | Long paths + Developer Mode |
| macOS Apple silicon | `torch` (mps) or `mlx` | Works | `pip install mlx` (even for torch) |
| macOS Intel | none | **Cannot run AirLLM** | Use `mock`, or run elsewhere |
| Docker CPU | `torch` (cpu) | Verified | Mount `/cache` |
| Docker CUDA | `torch` (cuda) | Works | `--gpus all` + mount `/cache` |

## Linux

The reference platform. `pip install airllm` brings a CUDA-enabled torch, so a machine with a
working NVIDIA driver needs nothing extra.

- Confirm the driver with `nvidia-smi` before blaming the server.
- `pip install bitsandbytes` to enable `--compression 4bit|8bit` (CUDA only), which is roughly 3x
  faster.
- Put `HF_HOME` and `AIRLLM_LAYER_SHARDS_PATH` on your fastest disk. Every token re-reads the
  layer shards, so this is the main performance lever.

## Windows

Windows works, with three platform-specific gotchas. All three are silent by default, which is
why they are worth doing up front.

### 1. torch from PyPI is CPU-only

```powershell
# WRONG on a GPU machine — silently CPU-only
pip install torch

# Right
pip install torch --index-url https://download.pytorch.org/whl/cu129
```

Nothing errors if you get this wrong; the GPU is simply never used. `airllm-server --doctor`
reports it as `torch is a CPU-only build` with the fix.

Match the index to your driver's CUDA version, which `nvidia-smi` reports: `cu129` for CUDA 12.9,
`cu126` for 12.6, `cpu` for CPU-only. `cu129` installs torch 2.13, which is compiled for GPU
architectures `sm_75`–`sm_120` (Turing through Blackwell / RTX 50-series). Confirm your card is
covered with:

```powershell
python -c "import torch; print(torch.cuda.get_arch_list())"
```

Which architectures are compiled in is a property of the torch build rather than the CUDA index
alone, so a card older than `sm_75` may need an older torch version, not just a different index.

### 2. Long paths

HuggingFace cache paths are deep, and Windows' legacy 260-character limit truncates them, giving
confusing `FileNotFoundError`s mid-download. In an **Administrator** PowerShell:

```powershell
New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" `
  -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force
```

Reboot, or at least restart the shell. Alternatively, keep paths short by pointing the cache near
the drive root:

```powershell
$env:HF_HOME = "D:\hf"
$env:AIRLLM_LAYER_SHARDS_PATH = "D:\shards"
```

### 3. Symlinks

`huggingface_hub` links files from its blob store into snapshot directories. Without symlink
permission, Windows copies instead — roughly doubling the disk used by an already large cache.

Enable **Developer Mode** (Settings → System → For developers), or run as Administrator. To keep
the warning quiet if you accept the copies:

```powershell
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
```

`--doctor` actively tests whether this user can create a symlink and reports the result.

### Other Windows notes

- **PowerShell environment variables** use `$env:NAME = "value"`, not `export`. Or use the CLI
  flags, which work identically everywhere.
- **`bitsandbytes`** has official Windows wheels only in recent versions. If `pip install
  bitsandbytes` fails, skip it and run without `--compression`.
- **WSL2 is a good option**: install Ubuntu-on-WSL2 and follow the Linux instructions. GPU
  passthrough works with a current NVIDIA driver on the Windows host, and you avoid all three
  gotchas above.
- **Antivirus** scanning of a very large cache directory can slow the per-token layer reads
  noticeably. Consider excluding the cache and shards directories.

## macOS

### Apple silicon (M1/M2/M3/M4)

```bash
pip install airllm
pip install mlx          # not optional, see below
```

**`mlx` is required on macOS even if you use the torch backend.** AirLLM's package `__init__`
imports `mlx` at import time on Darwin, so `import airllm` fails outright without it.

Two backends are available:

| | `--backend torch --device mps` | `--backend mlx` |
| --- | --- | --- |
| Architectures | Anything transformers supports | Llama family only |
| Sampling | Full (temperature, top_p, top_k) | **Greedy only** |
| Streaming | Real, per token | Real, per token |
| Recommended | Yes | Only if you specifically want MLX |

The MLX limitation is upstream: `AirLLMLlamaMlx.model_generate` accepts a `temperature` argument
but calls `sample(logits)` without passing it, so decoding is always greedy. The server advertises
this — with `--backend mlx`, a request asking for sampling gets a clear 400 rather than silently
deterministic output. `--lenient-params` downgrades that to a warning.

**bfloat16 and macOS versions.** torch supports bfloat16 on MPS only from macOS 14. Most modern
checkpoints are bfloat16, so on macOS 13 or older the server defaults to float32 — correct, but
about twice the memory. `--doctor` reports which applies. On an older macOS you can pass
`--dtype float16` for speed, but be aware fp16's narrower range can overflow to NaN on very deep
models, which is why it is not the default.

Apple silicon uses unified memory, so "GPU memory" is system RAM. AirLLM only holds a layer or two
at a time, which is what makes large models feasible; the disk for the shards is still the binding
constraint.

### Intel Macs

**Neither AirLLM backend can run on an Intel Mac.** `mlx` is Apple-silicon-only and has no Intel
build, and because `airllm` imports `mlx` on macOS, the package cannot be imported at all — this
affects the torch/MPS path too, not just the MLX one.

This is an upstream AirLLM constraint. Your options:

1. **`--backend mock`** for local API development. The full HTTP surface works: streaming, usage,
   stop sequences, errors, auth. Good for building and testing a client.
2. **Docker** — the CPU image is Linux, where `airllm` installs and runs normally. Verified
   working on an Intel Mac host:
   ```bash
   docker build -f docker/Dockerfile -t airllm-server:cpu .
   docker run --rm -p 8000:8000 -v airllm-cache:/cache \
     -e AIRLLM_MODEL=Qwen/Qwen2.5-0.5B-Instruct airllm-server:cpu
   ```
3. **Run the real model on a Linux/CUDA machine** and point your client at it.

Interestingly, torch's MPS backend *does* report available on Intel Macs (Metal via the integrated
or discrete GPU) and basic tensor ops work — but it does not help here, because the blocker is
AirLLM's `mlx` import, not the compute device.

## Docker

See [deployment.md](deployment.md#docker) for the full treatment. The two things that matter:

- **Mount a volume at `/cache`**, or every restart re-downloads and re-splits the checkpoint.
- **`--gpus all`** for the CUDA image. Without it the first request fails with `Found no NVIDIA
  driver on your system` — an explicit error rather than a silent CPU fallback, because the image
  sets `AIRLLM_DEVICE=cuda:0`. Override with `-e AIRLLM_DEVICE=cpu` to use the CUDA image on CPU.

The CUDA image defaults to CUDA 12.9 / torch `cu129`, whose GPU architecture list is
`sm_75, sm_80, sm_86, sm_90, sm_100, sm_120` — i.e. Turing through Blackwell (RTX 50-series).
Pascal (`sm_61`) and Volta (`sm_70`) are **not** in modern torch builds, so very old cards need an
older torch, not merely an older CUDA index; check with:

```bash
docker run --rm --entrypoint python airllm-server:cuda -c \
  "import torch; print(torch.cuda.get_arch_list())"
```

The CPU image is a useful escape hatch on any host that cannot run AirLLM natively, which includes
Intel Macs and any machine where you would rather not install a torch build.

## CPU-only, on any platform

CPU works and is genuinely useful for testing, small models, and machines with no GPU. Set
expectations accordingly:

- The server forces **float32** on CPU. float16 matmuls are unimplemented or pathologically slow
  there, and AirLLM would otherwise inherit the checkpoint's half precision.
- Measured on this project's CPU Docker image (Qwen2.5-0.5B-Instruct, 4-core x86 container):
  **~6 s per token** warm, and about **3 minutes** for the first request including download and
  split.
- Prefer small models (0.5B–3B) on CPU. A 70B model on CPU is minutes per token.
- `--compression` does not help here: it needs `bitsandbytes` and CUDA.
