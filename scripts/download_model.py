"""Download a model for WebFinderAI into models/.

    python scripts/download_model.py                        # default: Qwen2.5-3B-Instruct GGUF Q4_K_M (~2.1 GB, fast)
    python scripts/download_model.py --model qwen3-4b-bnb   # --smart on Windows: Qwen3-4B 4-bit (transformers)
    python scripts/download_model.py --model qwen3-4b-gguf  # --smart on a Mac: Qwen3-4B GGUF (~2.5 GB)
    python scripts/download_model.py --ipv4                 # if your IPv6 connection to huggingface.co is flaky

Each file is downloaded directly from Hugging Face with resume (a stalled or broken download
continues where it stopped) and checked against its SHA-256 from the Hub before it is used.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import socket
import sys
import time
from pathlib import Path

import httpx

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS = {
    # name: (Hugging Face repo, file patterns, folder under models/)
    "qwen2.5-3b-gguf": (
        "Qwen/Qwen2.5-3B-Instruct-GGUF",
        ["qwen2.5-3b-instruct-q4_k_m.gguf", "LICENSE", "README.md"],
        "qwen2.5-3b-instruct-gguf",
    ),
    "qwen3-4b-bnb": (  # --smart on Windows / NVIDIA (transformers + bitsandbytes)
        "unsloth/Qwen3-4B-Instruct-2507-bnb-4bit",
        ["*.json", "*.safetensors", "*.txt", "LICENSE*", "README.md"],
        "qwen3-4b-instruct-4bit",
    ),
    "qwen3-4b-gguf": (  # --smart on a Mac (llama.cpp + Metal)
        "unsloth/Qwen3-4B-Instruct-2507-GGUF",
        ["Qwen3-4B-Instruct-2507-Q4_K_M.gguf", "README.md"],
        "qwen3-4b-instruct-gguf",
    ),
}
HUB = "https://huggingface.co"
STALL_SECONDS = 30  # restart a request that receives nothing for this long


def force_ipv4() -> None:
    original = socket.getaddrinfo

    def ipv4_only(host, port, family=0, *args, **kwargs):
        return original(host, port, socket.AF_INET, *args, **kwargs)

    socket.getaddrinfo = ipv4_only


def list_files(client: httpx.Client, repo: str, patterns: list[str]) -> list[dict]:
    tree = client.get(f"{HUB}/api/models/{repo}/tree/main").raise_for_status().json()
    return [f for f in tree if f["type"] == "file" and any(fnmatch.fnmatch(f["path"], p) for p in patterns)]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def download(client: httpx.Client, repo: str, info: dict, dest: Path, attempts: int) -> None:
    target = dest / info["path"]
    size, expected = info["size"], (info.get("lfs") or {}).get("oid")
    if target.exists() and target.stat().st_size == size and (not expected or sha256(target) == expected):
        print(f"  {info['path']}: already downloaded")
        return
    part = target.with_name(target.name + ".part")
    url = f"{HUB}/{repo}/resolve/main/{info['path']}"
    for attempt in range(1, attempts + 1):
        have = part.stat().st_size if part.exists() else 0
        if have >= size:
            break
        try:
            headers = {"Range": f"bytes={have}-"} if have else {}
            with client.stream("GET", url, headers=headers, follow_redirects=True) as r:
                if r.status_code not in (200, 206):
                    raise httpx.HTTPStatusError(f"HTTP {r.status_code}", request=r.request, response=r)
                with part.open("ab" if r.status_code == 206 else "wb") as f:
                    for chunk in r.iter_bytes(1 << 20):
                        f.write(chunk)
                        have = f.tell()
                        print(f"\r  {info['path']}: {have / 1e9:.2f} / {size / 1e9:.2f} GB", end="", flush=True)
            print()
        except (httpx.HTTPError, OSError) as exc:
            print(f"\n  attempt {attempt}/{attempts} stopped at {have / 1e9:.2f} GB: {exc}; resuming", file=sys.stderr)
            time.sleep(min(20, 2 * attempt))
    if not part.exists() or part.stat().st_size != size:
        raise RuntimeError(f"{info['path']}: download incomplete")
    if expected:
        print(f"  {info['path']}: checking SHA-256…")
        if sha256(part) != expected:
            part.unlink()
            raise RuntimeError(f"{info['path']}: SHA-256 mismatch, file deleted; run the script again")
    part.replace(target)
    print(f"  {info['path']}: OK")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", choices=sorted(MODELS), default="qwen2.5-3b-gguf")
    parser.add_argument("--ipv4", action="store_true", help="connect over IPv4 only")
    parser.add_argument("--attempts", type=int, default=20)
    args = parser.parse_args()
    if args.ipv4:
        force_ipv4()
    repo, patterns, folder = MODELS[args.model]
    dest = MODELS_DIR / folder
    dest.mkdir(parents=True, exist_ok=True)
    timeout = httpx.Timeout(STALL_SECONDS, connect=15)
    with httpx.Client(timeout=timeout, headers={"User-Agent": "WebFinderAI-downloader/0.1"}) as client:
        files = list_files(client, repo, patterns)
        print(f"{repo}: {len(files)} files, {sum(f['size'] for f in files) / 1e9:.2f} GB -> {dest}")
        for info in files:
            download(client, repo, info, dest, args.attempts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
