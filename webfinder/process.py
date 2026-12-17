"""Run under the app's own name, so GPU/process monitors show "WebFinderAI" instead of "python".

* Windows: nvidia-smi lists the *executable* that uses the GPU. This copies the Python interpreter
  (python.exe and its DLLs) once to `.venv/webfinderai-bin/WebFinderAI.exe` and re-runs the command
  with it.
* macOS: Activity Monitor (and `ps`) show the executable's file name. This makes a symbolic link
  `.venv/webfinderai-bin/WebFinderAI` to the Python interpreter and re-runs the command through it.

In both cases Python finds the venv's `pyvenv.cfg` one folder up, so the named interpreter uses the
venv's packages. Elsewhere (Linux CI, no venv) the command simply runs as it is. Set
WEBFINDERAI_KEEP_PYTHON=1 to turn this off.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from webfinder import PROCESS_NAME

BIN_DIR = "webfinderai-bin"


def is_named_process(executable: str | None = None) -> bool:
    return Path(executable or sys.executable).stem.lower() == PROCESS_NAME.lower()


def should_relaunch(environ: dict | None = None, platform: str | None = None) -> bool:
    env = os.environ if environ is None else environ
    platform = platform or sys.platform
    return (
        platform in ("win32", "darwin")
        and sys.prefix != sys.base_prefix  # inside a venv: the named interpreter relies on its pyvenv.cfg
        and not is_named_process()
        and not env.get("WEBFINDERAI_KEEP_PYTHON")
    )


def base_python() -> Path:
    return Path(getattr(sys, "_base_executable", sys.executable))


def ensure_executable(venv: Path | None = None, base_dir: Path | None = None) -> Path:
    """Windows: create (or refresh) <venv>/webfinderai-bin/WebFinderAI.exe from the base Python install."""
    venv = Path(venv or sys.prefix)
    base_dir = Path(base_dir or base_python().parent)
    target_dir = venv / BIN_DIR
    target_dir.mkdir(exist_ok=True)
    exe = target_dir / f"{PROCESS_NAME}.exe"
    sources = [(base_dir / "python.exe", exe)] + [(dll, target_dir / dll.name) for dll in base_dir.glob("*.dll")]
    for src, dst in sources:
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)
    return exe


def ensure_link(venv: Path | None = None, interpreter: Path | None = None) -> Path:
    """macOS: create (or repair) the symbolic link <venv>/webfinderai-bin/WebFinderAI -> python."""
    venv = Path(venv or sys.prefix)
    target = Path(os.path.realpath(interpreter or base_python()))
    link_dir = venv / BIN_DIR
    link_dir.mkdir(exist_ok=True)
    link = link_dir / PROCESS_NAME
    if link.is_symlink() and Path(os.path.realpath(link)) == target:
        return link
    if link.exists() or link.is_symlink():
        link.unlink()
    link.symlink_to(target)
    return link


def run_named(module: str, main: Callable[[], int], argv: list[str] | None = None) -> int:
    """Re-run `python -m <module> <args>` under the app's name when possible, else call *main*."""
    if not should_relaunch():
        return main()
    try:
        exe = ensure_executable() if sys.platform == "win32" else ensure_link()
    except OSError as exc:  # e.g. a read-only venv: still run, just under the usual name
        print(f"note: could not create the {PROCESS_NAME} launcher ({exc}); running as python", file=sys.stderr)
        return main()
    root = str(Path(__file__).resolve().parent.parent)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [root, os.environ.get("PYTHONPATH")]))}
    args = sys.argv[1:] if argv is None else argv
    command = [str(exe), "-m", module, *args]
    if sys.platform != "win32":
        os.execve(command[0], command, env)  # noqa: S606 - replace this process; Ctrl+C then works as usual
    child = subprocess.Popen(command, env=env)  # noqa: S603
    while True:
        try:
            return child.wait()
        except KeyboardInterrupt:  # Ctrl+C reaches the child too; wait for it to exit cleanly
            continue
