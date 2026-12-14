# Deployment

This page covers long-running, production deployment. For the full set of ways to *run* the server
(virtual environments, CPU-only, GPU, Docker, Windows, WSL2), see [running.md](running.md).

## Contents

- [Docker (recommended)](#docker)
- [Docker Compose](#docker-compose)
- [Kubernetes](#kubernetes)
- [systemd](#systemd-bare-metal)
- [Windows service](#windows)
- [Behind a reverse proxy](#behind-a-reverse-proxy)
- [Production checklist](#production-checklist)
- [Sizing and capacity](#sizing-and-capacity)

## Docker

Two images: CPU-only, and CUDA. Build from the repository root.

```bash
# CPU (Linux, macOS or Windows host)
docker build -f docker/Dockerfile -t airllm-server:cpu .

# NVIDIA GPU
docker build -f docker/Dockerfile.cuda -t airllm-server:cuda .
```

### Choosing a CUDA version

The CUDA image defaults to CUDA 12.9 with torch's `cu129` wheels, installing torch 2.13 compiled
for GPU architectures `sm_75`–`sm_120` — Turing through Blackwell (RTX 50-series). Verify what a
built image supports:

```bash
docker run --rm --entrypoint python airllm-server:cuda -c \
  "import torch; print(torch.cuda.get_arch_list())"
```

Two build args target a different CUDA release. Override them together and keep them consistent,
and make sure the host driver is new enough (`nvidia-smi` reports its CUDA version):

```bash
docker build -f docker/Dockerfile.cuda -t airllm-server:cuda \
  --build-arg CUDA_IMAGE_TAG=12.6.3-runtime-ubuntu22.04 \
  --build-arg TORCH_INDEX=cu126 .
```

Which GPU architectures are compiled in is a property of the torch build rather than the CUDA
index alone, so a card older than `sm_75` may need an older torch version, not just a different
index. The image installs into a virtualenv, so either an Ubuntu 22.04 or 24.04 base tag works
despite their different PEP 668 behaviour.

The CUDA image is large — **11.8 GB**, because torch's CUDA wheels bundle the NVIDIA runtime
libraries as pip packages. Budget build-time disk accordingly (the CPU image is 1.4 GB).

**Always mount a volume at `/cache`.** Both images put the HuggingFace cache and AirLLM's
re-split layer shards there. Without it, every container restart re-downloads and re-splits the
whole checkpoint.

```bash
# CPU
docker run -d --name airllm -p 8000:8000 \
  -v airllm-cache:/cache \
  -e AIRLLM_MODEL=Qwen/Qwen2.5-0.5B-Instruct \
  airllm-server:cpu

# NVIDIA GPU — note --gpus all
docker run -d --name airllm -p 8000:8000 --gpus all \
  -v airllm-cache:/cache \
  -e AIRLLM_MODEL=meta-llama/Llama-3.3-70B-Instruct \
  -e HF_TOKEN=hf_... \
  -e AIRLLM_COMPRESSION=4bit \
  airllm-server:cuda
```

Forgetting `--gpus all` is the classic failure. The CUDA image sets `AIRLLM_DEVICE=cuda:0`, so it
does not silently fall back to CPU — the container starts and `/health` answers, but the first
request fails with a clear error:

```json
{"error": {"message": "Failed to load model '...': Found no NVIDIA driver on your system. ...",
           "type": "server_error", "code": "internal_error"}}
```

To confirm before sending a request, use `docker exec airllm airllm-server --doctor` or
`curl localhost:8000/health/platform`, which reports `torch has CUDA 12.9 support but no device is
visible`. To run the CUDA image deliberately on CPU, override `-e AIRLLM_DEVICE=cpu`.

Both images:

- run as a non-root user (uid 10001);
- expose `8000` and set `AIRLLM_HOST=0.0.0.0`;
- carry a `HEALTHCHECK` on `/health` with a long `start-period` (180s CPU, 300s CUDA) so the
  first model download does not mark the container unhealthy.

For a bind mount instead of a named volume, make sure it is writable by uid 10001:

```bash
mkdir -p /srv/airllm-cache && chown -R 10001:10001 /srv/airllm-cache
docker run -v /srv/airllm-cache:/cache ...
```

Verify a deployment in seconds, before any download, using the mock backend:

```bash
docker run --rm -p 8000:8000 -e AIRLLM_BACKEND=mock airllm-server:cpu
```

## Docker Compose

```bash
docker compose -f docker/docker-compose.yml up airllm-cpu     # CPU
docker compose -f docker/docker-compose.yml up airllm-cuda    # NVIDIA
docker compose -f docker/docker-compose.yml up airllm-mock    # no weights, API only
```

Override with environment variables or an `.env` file beside the compose file:

```bash
AIRLLM_MODEL=Qwen/Qwen2.5-7B-Instruct \
AIRLLM_SERVED_MODEL_NAME=gpt-4o-mini \
AIRLLM_API_KEY=super-secret \
docker compose -f docker/docker-compose.yml up airllm-cpu
```

The `airllm-cuda` service uses the modern `deploy.resources.reservations.devices` GPU syntax. On
older Compose versions, replace that block with `runtime: nvidia`.

## Kubernetes

A single-replica Deployment with a persistent volume for the cache. **Do not scale this
horizontally by adding replicas to share one cache volume** — each replica loads its own copy of
the model and they would contend on the same disk. Scale by running independent pods, each with
its own cache and its own GPU.

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: airllm
spec:
  replicas: 1
  selector:
    matchLabels: { app: airllm }
  template:
    metadata:
      labels: { app: airllm }
    spec:
      containers:
        - name: airllm
          image: airllm-server:cuda
          ports: [{ containerPort: 8000 }]
          env:
            - name: AIRLLM_MODEL
              value: meta-llama/Llama-3.3-70B-Instruct
            - name: AIRLLM_API_KEY
              valueFrom: { secretKeyRef: { name: airllm, key: api-key } }
            - name: HF_TOKEN
              valueFrom: { secretKeyRef: { name: airllm, key: hf-token } }
          resources:
            limits: { nvidia.com/gpu: 1 }
          volumeMounts:
            - { name: cache, mountPath: /cache }
          # The model download can take a long time; give startup a generous budget and keep
          # liveness from killing the pod mid-download.
          startupProbe:
            httpGet: { path: /health, port: 8000 }
            failureThreshold: 60
            periodSeconds: 30
          readinessProbe:
            httpGet: { path: /health, port: 8000 }
            periodSeconds: 15
      volumes:
        - name: cache
          persistentVolumeClaim: { claimName: airllm-cache }
```

Size the PVC at roughly 2x the model, on the fastest storage class available — every token reads
the shards.

## systemd (bare metal)

```ini
# /etc/systemd/system/airllm.service
[Unit]
Description=AirLLM OpenAI-compatible server
After=network-online.target

[Service]
Type=simple
User=airllm
WorkingDirectory=/opt/airllm-server
Environment=AIRLLM_MODEL=meta-llama/Llama-3.3-70B-Instruct
Environment=AIRLLM_LAYER_SHARDS_PATH=/nvme/airllm-shards
Environment=HF_HOME=/nvme/huggingface
EnvironmentFile=-/etc/airllm/secrets.env
ExecStart=/opt/airllm-server/.venv/bin/airllm-server --preload
Restart=on-failure
RestartSec=10
# The first start downloads and splits the checkpoint; do not let systemd give up on it.
TimeoutStartSec=infinity

[Install]
WantedBy=multi-user.target
```

Put `AIRLLM_API_KEY` and `HF_TOKEN` in `/etc/airllm/secrets.env` (mode 0600) rather than in the
unit file.

## Windows

For a long-running service, either use Docker Desktop with the WSL2 backend and the Compose setup
above, or wrap the process with [NSSM](https://nssm.cc/):

```powershell
nssm install AirLLM "C:\airllm-server\.venv\Scripts\airllm-server.exe" "--preload"
nssm set AirLLM AppEnvironmentExtra AIRLLM_MODEL=Qwen/Qwen2.5-7B-Instruct AIRLLM_DEVICE=cuda:0
nssm start AirLLM
```

See [platforms.md](platforms.md#windows) for the long-paths and symlink settings, which matter
more on Windows than anywhere else.

## Behind a reverse proxy

Streaming needs response buffering off, and the timeouts must tolerate seconds-per-token
generation. These are the settings people get wrong:

**nginx**

```nginx
location /v1/ {
    proxy_pass http://127.0.0.1:8000;
    proxy_http_version 1.1;
    proxy_set_header Connection "";

    # Without this, SSE arrives as one lump at the end.
    proxy_buffering off;
    chunked_transfer_encoding on;

    # A single long generation must not be cut off.
    proxy_read_timeout 3600s;
    proxy_send_timeout 3600s;
}
```

The images already send `X-Accel-Buffering: no` on streaming responses, which nginx honours, but
setting `proxy_buffering off` explicitly is more reliable across configurations.

**Caddy**

```
example.com {
    reverse_proxy 127.0.0.1:8000 {
        flush_interval -1          # disable buffering for SSE
        transport http { read_timeout 3600s }
    }
}
```

**Traefik**: set `--serversTransport.forwardingTimeouts.responseHeaderTimeout=3600s`; Traefik does
not buffer responses by default.

Terminate TLS at the proxy and keep the server bound to localhost, or restrict it with
`AIRLLM_HOST=127.0.0.1`.

## Production checklist

- [ ] **Run exactly one worker.** Never pass `--workers N` to uvicorn: each worker loads its own
      copy of the model and they contend for the same disk. Concurrency is handled inside the
      process by the single generation slot. Scale with separate machines/GPUs, not workers.
- [ ] **Mount persistent storage for `/cache`** (or set `HF_HOME` and
      `AIRLLM_LAYER_SHARDS_PATH`), on the fastest disk you have.
- [ ] **`--preload`** so the first user request does not pay for the download and split.
- [ ] **`--api-key`** if the port is reachable by anything you do not control. Bearer tokens only;
      `/health` stays open for probes.
- [ ] **`--max-max-tokens`** to cap what any single client can cost you.
- [ ] **`--max-queue-size`** tuned to your latency tolerance: at seconds per token, a queue of 32
      can mean a very long wait for the last request. Lower it to shed load sooner.
- [ ] **`AIRLLM_CORS_ORIGINS`** narrowed from the default `*` if browsers call it directly.
- [ ] **Proxy timeouts and buffering** as above.
- [ ] **Alert on `/health`**, and check `/health/platform` after any host or driver change — that is
      what catches a CPU-only torch wheel or a lost GPU.
- [ ] **Watch disk**, not just VRAM. The shards are the working set.

## Sizing and capacity

AirLLM trades throughput for memory, and capacity planning follows from that:

- **Throughput is roughly one request at a time.** With single-flight generation, N concurrent
  users see N-times the latency, not N-times the throughput. Plan for queueing.
- **Disk speed is the main performance lever.** NVMe versus SATA SSD versus network storage
  changes per-token time substantially, because every token re-reads every layer.
- **`--compression 4bit`** is roughly 3x faster and shrinks the shards; needs `bitsandbytes` and
  CUDA.
- **VRAM sets a floor, not a ceiling.** One layer plus the KV cache must fit; the model as a whole
  need not. A 4GB card genuinely serves a 70B model.
- Measured reference point from this project's CPU image (Qwen2.5-0.5B, 4-core x86 container):
  ~6 s/token warm, ~3 min for the first request including download and split. Treat it as a floor
  for what CPU-only feels like, and expect a GPU with NVMe to be considerably better.
