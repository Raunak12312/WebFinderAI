"""Run as a process named WebFinderAI.exe, so `nvidia-smi` shows the app's name instead of python.exe.

nvidia-smi lists the *executable* that uses the GPU. On Windows, inside a virtual environment,
this copies the Python interpreter (python.exe and its DLLs) once to `.venv/webfinderai-bin/WebFinderAI.exe`
and re-runs the command with it. Python finds the venv's `pyvenv.cfg` one folder up, so the copy
uses the venv's packages (PyTorch with CUDA, transformers…).

Elsewhere (Linux CI, no venv) the command simply runs as it is. Set WEBFINDERAI_KEEP_PYTHON=1 to turn
this off.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from webfinder import PROCESS_NAME


def is_named_process(executable: str | None = None) -> bool:
    return Path(executable or sys.executable).stem.lower() == PROCESS_NAME.lower()


def should_relaunch(environ: dict | None = None) -> bool:
    env = os.environ if environ is None else environ
    return (
        os.name == "nt"
        and sys.prefix != sys.base_prefix  # inside a venv: the copy relies on its pyvenv.cfg
        and not is_named_process()
        and not env.get("WEBFINDERAI_KEEP_PYTHON")
    )


def ensure_executable(venv: Path | None = None, base_dir: Path | None = None) -> Path:
    """Create (or refresh) <venv>/webfinderai-bin/WebFinderAI.exe from the base Python install."""
    venv = Path(venv or sys.prefix)
    base_dir = Path(base_dir or Path(getattr(sys, "_base_executable", sys.executable)).parent)
    target_dir = venv / "webfinderai-bin"
    target_dir.mkdir(exist_ok=True)
    exe = target_dir / f"{PROCESS_NAME}.exe"
    sources = [(base_dir / "python.exe", exe)] + [(dll, target_dir / dll.name) for dll in base_dir.glob("*.dll")]
    for src, dst in sources:
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)
    return exe


def run_named(module: str, main: Callable[[], int], argv: list[str] | None = None) -> int:
    """Re-run `python -m <module> <args>` as WebFinderAI.exe when possible, else call *main* directly."""
    if not should_relaunch():
        return main()
    try:
        exe = ensure_executable()
    except OSError as exc:  # e.g. a read-only venv: still run, just under the usual name
        print(f"note: could not create {PROCESS_NAME}.exe ({exc}); running as python.exe", file=sys.stderr)
        return main()
    root = str(Path(__file__).resolve().parent.parent)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [root, os.environ.get("PYTHONPATH")]))}
    args = sys.argv[1:] if argv is None else argv
    child = subprocess.Popen([str(exe), "-m", module, *args], env=env)  # noqa: S603
    while True:
        try:
            return child.wait()
        except KeyboardInterrupt:  # Ctrl+C reaches the child too; wait for it to exit cleanly
            continue
