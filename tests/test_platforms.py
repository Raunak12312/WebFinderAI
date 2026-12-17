"""Windows/NVIDIA and macOS/Apple Silicon code paths (simulated here; CI also runs them on a real Mac)."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

from webfinder import llm, process
from webfinder.console import mac_memory_info


def as_platform(monkeypatch, system: str, machine: str = "x86_64") -> None:
    monkeypatch.setattr(llm.sys, "platform", system)
    monkeypatch.setattr(llm.platform, "machine", lambda: machine)


# ----------------------------------------------------------------- device choice


def test_auto_device_per_platform(monkeypatch) -> None:
    as_platform(monkeypatch, "darwin", "arm64")
    assert llm.resolve_device("auto") == "metal"  # Apple Silicon: the GPU through Metal
    as_platform(monkeypatch, "darwin", "x86_64")
    assert llm.resolve_device("auto") == "cpu"  # Intel Mac
    as_platform(monkeypatch, "win32")
    monkeypatch.setattr(llm, "_nvidia_gpu_present", lambda: True)
    assert llm.resolve_device("auto") == "cuda"
    monkeypatch.setattr(llm, "_nvidia_gpu_present", lambda: False)
    assert llm.resolve_device("auto") == "cpu"
    assert llm.resolve_device("cpu") == "cpu"


def test_bad_device_choices(monkeypatch) -> None:
    as_platform(monkeypatch, "win32")
    with pytest.raises(RuntimeError, match="Apple Silicon"):
        llm.resolve_device("metal")
    with pytest.raises(ValueError, match="device must be"):
        llm.resolve_device("tpu")


def test_smart_model_per_platform(monkeypatch) -> None:
    as_platform(monkeypatch, "darwin", "arm64")
    assert llm.smart_model_dir() == llm.QWEN3_GGUF_DIR
    as_platform(monkeypatch, "win32")
    assert llm.smart_model_dir() == llm.BNB_MODEL_DIR


def test_transformers_model_on_a_mac_gives_a_clear_error(tmp_path, monkeypatch) -> None:
    as_platform(monkeypatch, "darwin", "arm64")
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(RuntimeError, match="qwen3-4b-gguf"):
        llm.load_llm(tmp_path)


def test_apple_chip_name(monkeypatch) -> None:
    class Done:
        stdout = "Apple M3\n"

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: Done())
    assert llm.apple_chip_name() == "Apple M3"

    def broken(*a, **k):
        raise FileNotFoundError("sysctl")

    monkeypatch.setattr(subprocess, "run", broken)
    assert llm.apple_chip_name() == "Apple Silicon"


# ----------------------------------------------------------------- process name


def test_relaunch_only_on_windows_and_macos_inside_a_venv(monkeypatch) -> None:
    monkeypatch.setattr(process.sys, "executable", "/x/.venv/bin/python")
    monkeypatch.setattr(process.sys, "prefix", "/x/.venv")
    monkeypatch.setattr(process.sys, "base_prefix", "/usr")
    assert process.should_relaunch({}, platform="darwin") and process.should_relaunch({}, platform="win32")
    assert not process.should_relaunch({}, platform="linux")
    assert not process.should_relaunch({"WEBFINDERAI_KEEP_PYTHON": "1"}, platform="darwin")
    monkeypatch.setattr(process.sys, "executable", "/x/.venv/webfinderai-bin/WebFinderAI")
    assert not process.should_relaunch({}, platform="darwin")  # already running under the app's name


def _can_symlink(tmp_path: Path) -> bool:
    try:
        os.symlink(tmp_path, tmp_path / "probe")
        return True
    except (OSError, NotImplementedError):  # Windows without developer mode
        return False


def test_mac_link_is_created_and_repaired(tmp_path) -> None:
    if not _can_symlink(tmp_path):
        pytest.skip("this system does not allow symbolic links (runs on the macOS CI job)")
    venv, python_a, python_b = tmp_path / "venv", tmp_path / "python3.11", tmp_path / "python3.12"
    venv.mkdir()
    python_a.write_text("a")
    python_b.write_text("b")
    link = process.ensure_link(venv, python_a)
    assert link.name == "WebFinderAI" and link.is_symlink() and link.read_text() == "a"
    assert process.ensure_link(venv, python_a) == link  # unchanged
    assert process.ensure_link(venv, python_b).read_text() == "b"  # Python was upgraded: re-pointed


# ----------------------------------------------------------------- mac `gpu` command


def test_mac_memory_info() -> None:
    outputs = {
        "sysctl": "17179869184\n",
        "ps": " 2843648\n",
        "system_profiler": '{"SPDisplaysDataType": [{"sppci_model": "Apple M3", "sppci_cores": "10"}]}',
    }

    class Result:
        def __init__(self, out: str) -> None:
            self.stdout = out

    info = mac_memory_info(123, run=lambda cmd, **k: Result(outputs[Path(cmd[0]).name]))
    assert info["Unified memory"].startswith("16 GB")
    assert "2,777 MiB" in info["This process"]
    assert info["GPU cores"] == "10"
    assert mac_memory_info(1, run=lambda cmd, **k: Result("")) == {}  # nothing available: no crash


# ----------------------------------------------------------------- downloads and setup script


def test_download_presets_cover_both_platforms() -> None:
    path = Path(__file__).resolve().parent.parent / "scripts" / "download_model.py"
    spec = importlib.util.spec_from_file_location("download_model", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert set(module.MODELS) == {"qwen2.5-3b-gguf", "qwen3-4b-bnb", "qwen3-4b-gguf"}
    repo, files, folder = module.MODELS["qwen3-4b-gguf"]
    assert files[0].endswith(".gguf") and (module.MODELS_DIR / folder) == llm.QWEN3_GGUF_DIR


def test_mac_setup_script_pins_a_checked_metal_wheel() -> None:
    script = (Path(__file__).resolve().parent.parent / "scripts" / "setup_mac.sh").read_text(encoding="utf-8")
    assert "set -euo pipefail" in script and "uname -m" in script
    assert "macosx_11_0_arm64.whl#sha256=" in script and "releases/download/" in script
    assert "--model qwen2.5-3b-gguf" in script and "--model qwen3-4b-gguf" in script
    assert sys.version_info >= (3, 10)
