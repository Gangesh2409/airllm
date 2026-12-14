# CPU-only image. Works on Linux, macOS and Windows hosts (Docker Desktop / WSL2).
# For NVIDIA GPUs use docker/Dockerfile.cuda instead.
#
#   docker build -f docker/Dockerfile -t airllm-server:cpu .
#   docker run --rm -p 8000:8000 -v airllm-cache:/cache \
#       -e AIRLLM_MODEL=Qwen/Qwen2.5-0.5B-Instruct airllm-server:cpu

FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    # Keep every download and the re-split layer shards on one mountable volume, so a container
    # restart does not re-download the checkpoint.
    HF_HOME=/cache/huggingface \
    AIRLLM_LAYER_SHARDS_PATH=/cache/shards \
    AIRLLM_HOST=0.0.0.0 \
    AIRLLM_PORT=8000

# curl is used by the container healthcheck.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# The CPU-only torch wheel is a fraction of the CUDA one (~200MB vs ~2.5GB). Installed as its own
# layer, before the app, so editing source does not re-download it.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch

COPY pyproject.toml README.md ./
COPY airllm_server ./airllm_server
RUN pip install . && pip install airllm

# Runs unprivileged; /cache must be writable by this user.
RUN useradd --create-home --uid 10001 airllm \
    && mkdir -p /cache/huggingface /cache/shards \
    && chown -R airllm:airllm /cache /app
USER airllm

VOLUME ["/cache"]
EXPOSE 8000

# start-period is generous: the first model load downloads and re-splits the checkpoint.
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

ENTRYPOINT ["airllm-server"]
CMD ["--device", "cpu"]
