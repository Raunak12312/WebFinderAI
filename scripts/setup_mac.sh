#!/usr/bin/env bash
# Set up WebFinderAI on an Apple Silicon Mac (M1, M2, M3, M4).
#
#   bash scripts/setup_mac.sh            # fast model only (Qwen2.5-3B, ~2.1 GB)
#   bash scripts/setup_mac.sh --smart    # also the smart model (Qwen3-4B, ~2.5 GB more)
#
# Needs: uv (brew install uv). Both models run on the Apple GPU through llama.cpp + Metal.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
WITH_SMART=0
[[ "${1:-}" == "--smart" ]] && WITH_SMART=1

# Official prebuilt llama-cpp-python with Metal for Apple Silicon + Python 3.11 (no compiler needed),
# from the project's GitHub releases; pip/uv check the SHA-256 after downloading.
METAL_WHEEL="https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.19-metal/llama_cpp_python-0.3.19-cp311-cp311-macosx_11_0_arm64.whl#sha256=afc2e082ab4ae1af07444f356f02ee5b3fd908cff01924989b8ed37d932ca790"

say() { printf '\033[1;36m==>\033[0m %s\n' "$*"; }
fail() { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }

[[ "$(uname -s)" == "Darwin" ]] || fail "this script is for macOS"
[[ "$(uname -m)" == "arm64" ]] || fail "needs an Apple Silicon Mac (M1/M2/M3/M4); Intel Macs are not supported"
command -v uv >/dev/null || fail "uv is not installed. Install it with:  brew install uv   (or see https://docs.astral.sh/uv/)"

say "Creating the Python 3.11 environment (.venv)"
uv venv --python 3.11 .venv
PY="$ROOT/.venv/bin/python"

say "Installing llama.cpp with Metal (Apple GPU) support"
uv pip install --python "$PY" "llama-cpp-python @ $METAL_WHEEL"

say "Installing WebFinderAI"
uv pip install --python "$PY" -e ".[dev]"

say "Checking that llama.cpp can use the Apple GPU"
"$PY" -c "import llama_cpp, sys; ok = llama_cpp.llama_supports_gpu_offload(); print('    Metal GPU offload:', ok); sys.exit(0 if ok else 1)" \
  || fail "this llama.cpp build cannot use the GPU"

say "Downloading the fast model (Qwen2.5-3B, ~2.1 GB)"
"$PY" scripts/download_model.py --model qwen2.5-3b-gguf
if [[ $WITH_SMART == 1 ]]; then
  say "Downloading the smart model (Qwen3-4B, ~2.5 GB)"
  "$PY" scripts/download_model.py --model qwen3-4b-gguf
fi

say "Adding the webfinderai command"
mkdir -p "$HOME/.local/bin"
ln -sf "$ROOT/.venv/bin/webfinderai" "$HOME/.local/bin/webfinderai"
NEXT="type:  webfinderai"
case ":$PATH:" in
  *":$HOME/.local/bin:"*) ;;
  *)
    if ! grep -qs '.local/bin' "$HOME/.zshrc"; then
      printf '\n# WebFinderAI and other user commands\nexport PATH="$HOME/.local/bin:$PATH"\n' >> "$HOME/.zshrc"
      say "Added ~/.local/bin to your PATH in ~/.zshrc"
    fi
    NEXT="open a new Terminal window, then type:  webfinderai"
    ;;
esac

say "Done. To start WebFinderAI, $NEXT"
[[ $WITH_SMART == 1 ]] && say "For the smart model:  webfinderai --smart"
exit 0
