"""Tests for platform detection, dtype defaults and the preflight."""

from __future__ import annotations

import pytest

from airllm_server import platform_support as ps


# --------------------------------------------------------------------------------------
# dtype defaults per device
# --------------------------------------------------------------------------------------


def test_cpu_defaults_to_float32():
    """float16 matmul is unimplemented or pathologically slow on CPU."""
    assert ps.recommended_dtype("cpu") == "float32"


def test_cuda_keeps_the_checkpoint_dtype():
    """None means AirLLM keeps the checkpoint's own dtype (bfloat16 for modern models)."""
    assert ps.recommended_dtype("cuda:0") is None


def test_mps_uses_float32_before_macos_14(monkeypatch):
    """torch has no bfloat16 on MPS before macOS 14, and most checkpoints are bfloat16."""
    monkeypatch.setattr(ps, "macos_version", lambda: (13, 6))
    assert ps.recommended_dtype("mps") == "float32"


def test_mps_keeps_checkpoint_dtype_on_macos_14_plus(monkeypatch):
    monkeypatch.setattr(ps, "macos_version", lambda: (14, 4))
    assert ps.recommended_dtype("mps") is None


def test_mps_bfloat16_gate(monkeypatch):
    monkeypatch.setattr(ps, "macos_version", lambda: (13, 0))
    assert ps.mps_supports_bfloat16() is False
    monkeypatch.setattr(ps, "macos_version", lambda: (15, 1))
    assert ps.mps_supports_bfloat16() is True


def test_macos_version_parses_or_returns_zero():
    major, minor = ps.macos_version()
    assert isinstance(major, int) and isinstance(minor, int)
    if not ps.is_macos():
        assert (major, minor) == (0, 0)


# --------------------------------------------------------------------------------------
# device selection
# --------------------------------------------------------------------------------------


def test_recommended_device_is_a_known_device():
    assert ps.recommended_device().split(":")[0] in {"cuda", "mps", "cpu"}


def test_torch_info_never_raises():
    info = ps.torch_info()
    assert isinstance(info.installed, bool)
    if info.installed and not info.error:
        assert info.version


# --------------------------------------------------------------------------------------
# preflight
# --------------------------------------------------------------------------------------


def test_run_checks_never_raises_and_covers_the_essentials():
    checks = ps.run_checks()
    names = {c.name for c in checks}
    assert {"platform", "torch", "disk space", "selected device"} <= names
    assert all(c.status in {ps.OK, ps.WARN, ps.FAIL} for c in checks)


def test_run_checks_reports_backend_when_given_settings():
    from airllm_server.config import load_settings

    checks = ps.run_checks(load_settings())
    assert any(c.name == "selected backend" for c in checks)


def test_run_checks_survives_a_broken_torch(monkeypatch):
    """A half-installed torch must produce a FAIL check, not a traceback."""
    monkeypatch.setattr(ps, "torch_info",
                        lambda: ps.TorchInfo(installed=True, error="ImportError: broken"))
    checks = ps.run_checks()
    torch_check = next(c for c in checks if c.name == "torch")
    assert torch_check.status == ps.FAIL
    assert "broken" in torch_check.detail


def test_cpu_only_torch_build_warns_about_the_cuda_index(monkeypatch):
    """The most common GPU-machine mistake: installing the default CPU-only wheel."""
    monkeypatch.setattr(ps, "is_macos", lambda: False)
    monkeypatch.setattr(ps, "is_windows", lambda: False)
    monkeypatch.setattr(ps, "torch_info", lambda: ps.TorchInfo(
        installed=True, version="2.5.0+cpu", cuda_build=None, cuda_available=False))
    cuda_check = next(c for c in ps.run_checks() if c.name == "cuda")
    assert cuda_check.status == ps.WARN
    assert "download.pytorch.org/whl/cu" in cuda_check.hint


def test_cuda_build_without_a_visible_device_warns(monkeypatch):
    """The classic Docker mistake: forgetting --gpus all."""
    monkeypatch.setattr(ps, "is_macos", lambda: False)
    monkeypatch.setattr(ps, "is_windows", lambda: False)
    monkeypatch.setattr(ps, "torch_info", lambda: ps.TorchInfo(
        installed=True, version="2.5.0+cu124", cuda_build="12.4", cuda_available=False))
    cuda_check = next(c for c in ps.run_checks() if c.name == "cuda")
    assert cuda_check.status == ps.WARN
    assert "--gpus all" in cuda_check.hint


def test_windows_symlink_check_runs_on_any_platform():
    """The Windows-only check must be exercisable everywhere; POSIX allows symlinks."""
    check = ps._windows_symlink_check()
    assert check.name == "windows symlinks"
    assert check.status in {ps.OK, ps.WARN}
    if check.status == ps.WARN:
        assert "Developer Mode" in check.hint


def test_windows_checks_are_included_on_windows(monkeypatch):
    monkeypatch.setattr(ps, "is_windows", lambda: True)
    monkeypatch.setattr(ps, "is_macos", lambda: False)
    assert any(c.name == "windows symlinks" for c in ps.run_checks())


def test_macos_checks_include_mlx(monkeypatch):
    """mlx is required for airllm to import at all on macOS, so it must be reported there."""
    monkeypatch.setattr(ps, "is_macos", lambda: True)
    monkeypatch.setattr(ps, "is_windows", lambda: False)
    assert any(c.name == "mlx" for c in ps.run_checks())


def test_format_checks_renders_every_check_and_its_hint():
    rendered = ps.format_checks([
        ps.Check("alpha", ps.OK, "fine"),
        ps.Check("beta", ps.FAIL, "broken", "do the thing"),
    ])
    assert "alpha" in rendered and "beta" in rendered
    assert "do the thing" in rendered
    assert "1 blocking problem(s)" in rendered


def test_shard_disk_target_prefers_the_configured_path(tmp_path):
    assert ps.shard_disk_target(str(tmp_path)) == tmp_path


def test_shard_disk_target_walks_up_to_an_existing_parent(tmp_path):
    missing = tmp_path / "does" / "not" / "exist"
    assert ps.shard_disk_target(str(missing)) == tmp_path


# --------------------------------------------------------------------------------------
# CLI + HTTP surfaces
# --------------------------------------------------------------------------------------


def test_doctor_cli_exits_nonzero_only_on_failures(monkeypatch, capsys):
    from airllm_server.__main__ import main

    monkeypatch.setattr(ps, "run_checks", lambda settings=None: [ps.Check("x", ps.OK, "fine")])
    assert main(["--doctor", "--backend", "mock"]) == 0
    assert "Ready." in capsys.readouterr().out

    monkeypatch.setattr(ps, "run_checks",
                        lambda settings=None: [ps.Check("x", ps.FAIL, "nope", "fix it")])
    assert main(["--doctor", "--backend", "mock"]) == 1


def test_health_platform_endpoint(client):
    body = client.get("/health/platform").json()
    assert body["status"] in {"ok", "fail"}
    assert any(check["name"] == "selected device" for check in body["checks"])


def test_health_platform_is_public_without_an_api_key(make_client):
    client = make_client(api_keys=["secret"])
    assert client.get("/health/platform").status_code == 200
    assert client.get("/v1/models").status_code == 401


def test_health_reports_the_resolved_device(client):
    assert client.get("/health").json()["device"].split(":")[0] in {"cuda", "mps", "cpu"}
