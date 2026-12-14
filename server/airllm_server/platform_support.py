"""Platform detection and environment preflight.

AirLLM has meaningfully different requirements on CUDA, CPU-only machines, and Apple silicon,
and the failure modes are mostly at install time rather than run time (a CPU-only torch wheel on
a machine with a GPU, a missing mlx on macOS, no disk space for the layer shards). This module
centralises the detection so the server picks safe defaults, and ``--doctor`` can report the
whole picture before anyone waits on a multi-gigabyte download.
"""

from __future__ import annotations

import os
import platform
import shutil
import sys
from dataclasses import dataclass, field
from importlib import util as importlib_util
from pathlib import Path
from typing import List, Optional, Tuple

OK = "ok"
WARN = "warn"
FAIL = "fail"


@dataclass
class Check:
    name: str
    status: str
    detail: str
    hint: str = ""


@dataclass
class TorchInfo:
    installed: bool = False
    version: Optional[str] = None
    cuda_build: Optional[str] = None
    """The CUDA version torch was *built* with. None means a CPU-only wheel."""
    cuda_available: bool = False
    devices: List[str] = field(default_factory=list)
    mps_available: bool = False
    error: Optional[str] = None


def module_installed(name: str) -> bool:
    try:
        return importlib_util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def is_windows() -> bool:
    return sys.platform == "win32"


def is_macos() -> bool:
    return sys.platform == "darwin"


def is_apple_silicon() -> bool:
    return is_macos() and platform.machine() in {"arm64", "aarch64"}


def macos_version() -> Tuple[int, int]:
    if not is_macos():
        return (0, 0)
    raw = platform.mac_ver()[0]
    parts = [int(p) for p in raw.split(".")[:2] if p.isdigit()]
    while len(parts) < 2:
        parts.append(0)
    return (parts[0], parts[1])


def mps_supports_bfloat16() -> bool:
    """torch only supports bfloat16 on the MPS backend from macOS 14."""
    return macos_version()[0] >= 14


def torch_info() -> TorchInfo:
    if not module_installed("torch"):
        return TorchInfo(installed=False)
    try:
        import torch
    except Exception as exc:  # noqa: BLE001 - a broken install must not crash the preflight
        return TorchInfo(installed=True, error=f"{type(exc).__name__}: {exc}")

    info = TorchInfo(
        installed=True,
        version=torch.__version__,
        cuda_build=getattr(torch.version, "cuda", None),
    )
    try:
        info.cuda_available = torch.cuda.is_available()
        if info.cuda_available:
            info.devices = [torch.cuda.get_device_name(i)
                            for i in range(torch.cuda.device_count())]
    except Exception:  # noqa: BLE001
        pass
    mps = getattr(torch.backends, "mps", None)
    if mps is not None:
        try:
            info.mps_available = bool(mps.is_available())
        except Exception:  # noqa: BLE001
            pass
    return info


def recommended_device() -> str:
    info = torch_info()
    if info.cuda_available:
        return "cuda:0"
    if info.mps_available:
        return "mps"
    return "cpu"


def recommended_dtype(device: str) -> Optional[str]:
    """Safe default dtype per device, or None to use the checkpoint's own dtype.

    * CPU: float16 matmuls are unimplemented or pathologically slow, so float32.
    * MPS before macOS 14: torch has no bfloat16 there, and most modern checkpoints are
      bfloat16, so float32 (correct, ~2x the memory). float16 is faster but overflows to
      NaN on very deep models, which is too sharp an edge for a default.
    * Otherwise: None -> AirLLM keeps the checkpoint dtype (bfloat16 for modern models).
    """
    if device.startswith("cpu"):
        return "float32"
    if device.startswith("mps") and not mps_supports_bfloat16():
        return "float32"
    return None


def shard_disk_target(layer_shards_saving_path: Optional[str]) -> Path:
    """Where AirLLM will write per-layer shards, for the free-space check."""
    if layer_shards_saving_path:
        path = Path(layer_shards_saving_path)
    else:
        hf_home = os.environ.get("HF_HOME")
        path = Path(hf_home) if hf_home else Path.home() / ".cache" / "huggingface"
    while not path.exists() and path.parent != path:
        path = path.parent
    return path


def _windows_symlink_check() -> Check:
    """huggingface_hub prefers symlinks; without them on Windows it copies, doubling disk use."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "target.txt"
        target.write_text("x")
        link = Path(tmp) / "link.txt"
        try:
            link.symlink_to(target)
        except (OSError, NotImplementedError):
            return Check(
                "windows symlinks", WARN, "not permitted for this user",
                "huggingface_hub will copy files instead of symlinking them, which roughly "
                "doubles the disk used by the cache. Enable Developer Mode in Windows Settings, "
                "or run as Administrator, to allow symlinks.")
    return Check("windows symlinks", OK, "permitted")


def run_checks(settings=None) -> List[Check]:
    """Preflight the environment. Never raises: every problem becomes a Check."""
    checks: List[Check] = []

    checks.append(Check(
        "platform", OK,
        f"{platform.system()} {platform.release()} ({platform.machine()}), "
        f"Python {platform.python_version()}"))

    if sys.version_info < (3, 9):
        checks.append(Check("python version", FAIL, platform.python_version(),
                            "This server requires Python 3.9 or newer."))

    # --- torch ---
    info = torch_info()
    if not info.installed:
        checks.append(Check(
            "torch", FAIL, "not installed",
            "pip install airllm (which installs torch). Only the 'mock' backend works without it."))
    elif info.error:
        checks.append(Check("torch", FAIL, info.error, "Reinstall torch."))
    else:
        checks.append(Check("torch", OK, info.version or "unknown"))

        if info.cuda_available:
            checks.append(Check("cuda", OK,
                                f"available (torch built with CUDA {info.cuda_build}), "
                                f"{len(info.devices)} device(s): {', '.join(info.devices)}"))
        elif info.cuda_build:
            checks.append(Check(
                "cuda", WARN,
                f"torch has CUDA {info.cuda_build} support but no device is visible",
                "Check the NVIDIA driver with `nvidia-smi`. In Docker, pass `--gpus all`."))
        elif is_macos():
            pass  # CUDA is simply not a thing here; the MPS check below covers it.
        else:
            checks.append(Check(
                "cuda", WARN, "torch is a CPU-only build",
                "If this machine has an NVIDIA GPU, reinstall torch from the CUDA index: "
                "pip install --force-reinstall torch --index-url "
                "https://download.pytorch.org/whl/cu129"))

        if is_macos():
            # Metal is also exposed on Intel Macs (via the integrated or discrete GPU), so this
            # is not an Apple-silicon-only capability.
            label = "mps (metal gpu)"
            if info.mps_available:
                detail = "available" if is_apple_silicon() else "available (Intel Mac, Metal)"
                hint = ""
                if not mps_supports_bfloat16():
                    detail += f" - macOS {'.'.join(map(str, macos_version()))}: no bfloat16"
                    hint = ("torch supports bfloat16 on MPS only from macOS 14, so float32 is "
                            "used instead (correct, but ~2x the memory). Upgrade macOS, or pass "
                            "--dtype float16 for speed at the risk of overflow on deep models.")
                checks.append(Check(label, OK, detail, hint))
            elif is_apple_silicon():
                checks.append(Check(
                    label, WARN, "not available",
                    "Install a torch build with MPS support (pip install torch); "
                    "generation will fall back to CPU."))

    # --- airllm ---
    if module_installed("airllm"):
        try:
            import airllm  # noqa: F401

            checks.append(Check("airllm", OK, "installed and importable"))
        except Exception as exc:  # noqa: BLE001
            hint = "pip install airllm"
            if is_macos():
                hint = ("On macOS the airllm package imports mlx at import time, so Apple "
                        "silicon needs `pip install mlx` even to use the torch backend. mlx has "
                        "no Intel-Mac build, so neither AirLLM backend can run on an Intel Mac "
                        "— use AIRLLM_BACKEND=mock locally and run the model on Linux/CUDA.")
            checks.append(Check("airllm", FAIL, f"installed but not importable: {exc}", hint))
    else:
        checks.append(Check("airllm", FAIL, "not installed",
                            "pip install airllm. Without it, only AIRLLM_BACKEND=mock works."))

    # --- optional extras ---
    if is_macos():
        checks.append(Check(
            "mlx", OK if module_installed("mlx") else WARN,
            "installed" if module_installed("mlx") else "not installed",
            "" if module_installed("mlx") else
            "Required on macOS for airllm to import at all (Apple silicon only): pip install mlx"))

    if module_installed("bitsandbytes"):
        checks.append(Check("bitsandbytes", OK, "installed (4bit/8bit compression available)"))
    else:
        checks.append(Check(
            "bitsandbytes", WARN, "not installed",
            "Only needed for AIRLLM_COMPRESSION=4bit|8bit, which needs CUDA: "
            "pip install bitsandbytes"))

    if is_windows():
        checks.append(_windows_symlink_check())

    # --- disk ---
    target = shard_disk_target(getattr(settings, "layer_shards_saving_path", None))
    try:
        free_gb = shutil.disk_usage(target).free / 1024 ** 3
        status = OK if free_gb >= 60 else (WARN if free_gb >= 20 else FAIL)
        checks.append(Check(
            "disk space", status, f"{free_gb:.0f} GB free at {target}",
            "" if status == OK else
            "AirLLM stores the original checkpoint plus a re-split per-layer copy, so budget "
            "roughly 2x the model size (a 70B bf16 model needs ~280GB). Point "
            "AIRLLM_LAYER_SHARDS_PATH at a bigger, fast disk, and consider "
            "AIRLLM_DELETE_ORIGINAL=true to drop the original after splitting."))
    except OSError as exc:
        checks.append(Check("disk space", WARN, f"could not check {target}: {exc}"))

    # --- runtime selection ---
    device = recommended_device()
    dtype = recommended_dtype(device)
    checks.append(Check("selected device", OK,
                        f"{device} (dtype: {dtype or 'checkpoint default'})"))

    if settings is not None:
        try:
            from .backends import resolve_backend_name

            checks.append(Check("selected backend", OK, resolve_backend_name(settings)))
        except Exception as exc:  # noqa: BLE001
            message = getattr(exc, "message", str(exc))
            checks.append(Check("selected backend", FAIL, "none usable", message))

    return checks


def format_checks(checks: List[Check]) -> str:
    symbols = {OK: "[ ok ]", WARN: "[warn]", FAIL: "[FAIL]"}
    width = max(len(c.name) for c in checks)
    lines = ["AirLLM server preflight", "=" * 60]
    for check in checks:
        lines.append(f"{symbols[check.status]} {check.name.ljust(width)}  {check.detail}")
        if check.hint:
            for wrapped in _wrap(check.hint, width + 10):
                lines.append(wrapped)
    lines.append("=" * 60)
    failures = sum(1 for c in checks if c.status == FAIL)
    warnings = sum(1 for c in checks if c.status == WARN)
    if failures:
        lines.append(f"{failures} blocking problem(s), {warnings} warning(s). "
                     f"The server can still run with AIRLLM_BACKEND=mock.")
    elif warnings:
        lines.append(f"Ready, with {warnings} warning(s).")
    else:
        lines.append("Ready.")
    return "\n".join(lines)


def _wrap(text: str, indent: int, width: int = 96) -> List[str]:
    import textwrap

    pad = " " * indent
    return [pad + line for line in textwrap.wrap(text, width=width - indent)] or []
