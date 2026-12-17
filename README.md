# ✦ WebFinderAI

**A local AI model on your own GPU that can search and read the web.** Ask a question; the model
decides when it needs the internet, calls tools (web search, read a page, Wikipedia, calculator,
clock), reads the results and answers **with numbered sources**, usually in **2–10 seconds**.
The model runs inside the app's own process on a 6 GB laptop GPU (NVIDIA on Windows) or an
Apple Silicon Mac: no cloud AI and no API keys.

![CI](https://github.com/Raunak12312/WebFinderAI/actions/workflows/ci.yml/badge.svg)
![Model](https://img.shields.io/badge/model-Qwen2.5--3B%20GGUF%20%7C%20Qwen3--4B-blue)
![GPU](https://img.shields.io/badge/GPU-NVIDIA%204%E2%80%936%20GB-76b900)
![Mac](https://img.shields.io/badge/macOS-Apple%20Silicon%20(Metal)-black)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

```
🌐 webfinderai ❯ who won the 2026 FIFA World Cup?
  🔎 web_search  query=2026 FIFA World Cup winner  max_results=5
      ✓ 5 results · read [1]  2.5 s
╭─ 🤖 WebFinderAI ──────────────────────────────────────────────────────────────────────╮
│  Spain won the 2026 FIFA World Cup, beating Argentina 1-0 in extra time [2].          │
╰────────────────────────────── 🔧 1 tool call · 60 tokens · ⚡ 52.9 tok/s · ⌛ 3.7 s ─╯
📚 Sources
  [2]  2026 FIFA World Cup - Wikipedia
       https://en.wikipedia.org/wiki/2026_FIFA_World_Cup
```

## Contents

[Architecture](#architecture) · [What happens when you ask](#what-happens-when-you-ask-a-question) ·
[Tech stack](#tech-stack) · [Requirements](#requirements-minimum-gpu) · [Fast or smart](#two-models-fast-or-smart) ·
Quick start: [macOS](#quick-start-macos-apple-silicon) / [Windows](#quick-start-windows) · [Commands](#console-commands) · [Safety](#safety) ·
[Design decisions](#design-decisions) · [Project layout](#project-layout) · [Limitations](#limitations)

## Architecture

```
┌───────────────────────────────────────────────────────────────────────────────┐
│  You type `webfinderai` in Command Prompt / PowerShell / Windows Terminal     │
└───────────────┬───────────────────────────────────────────────────────────────┘
                │  webfinderai.exe (launcher)  ──►  restarts itself as WebFinderAI.exe
                ▼
┌──────────────────────── WebFinderAI.exe (one process) ────────────────────────┐
│                                                                               │
│  ① CONSOLE (console.py)      prompt, commands, live view, colours, history    │
│          │ question                                    ▲ streamed text,      │
│          ▼                                             │ tool events          │
│  ② AGENT (agent.py)          the loop: model → tools → model → answer        │
│          │                          │                                         │
│          ▼                          ▼                                         │
│  ③ LLM ENGINE (llm.py)      ④ TOOLS (tools.py)                                │
│     llama.cpp: CUDA or Metal   web_search · fetch_page · wikipedia            │
│     transformers: CUDA         calculator · current_time · numbered sources   │
│                                     │                                         │
│                                     ▼                                         │
│                             ⑤ SAFE NETWORK (net.py)                           │
│                                URL checks · private-IP block · size limits    │
└─────────────────────────────────────┬─────────────────────────────────────────┘
                                      ▼
            Internet: Google / Bing / Yahoo / DuckDuckGo, websites, Wikipedia API

   GPU: holds the model (2.1 GB fast / 2.65 GB smart) + working memory
   Disk: models\ (offline model files) · .webfinderai_history (your typed commands)
```

| # | Layer | File | Job |
|---|---|---|---|
| ① | **Console** | `console.py` | Reads input (Tab completion, history, block cursor), shows the logo and command list, tool calls live, the answer panel, sources and stats. Turns on full colours in the classic Windows console. |
| ② | **Agent** | `agent.py` | The loop. Keeps the conversation, sends it to the model, runs the tools it asks for, feeds results back (max 6 model calls per question). Safeguards: "check the web first" retry, citation clean-up, Ctrl+C rollback. |
| ③ | **LLM engine** | `llm.py` | Loads the model on the GPU **inside this process**, builds the prompt from the model's own chat template, streams tokens and finds `<tool_call>{…}</tool_call>` blocks. Two interchangeable engines behind one interface. |
| ④ | **Tools** | `tools.py` | Functions the model can call, each described to it by a JSON schema. Every web result gets a number `[1]`, `[2]`… for citations. |
| ⑤ | **Safe network** | `net.py` | Every URL is checked: http/https only, public addresses only (router, local network and localhost are blocked), every redirect re-checked, size and time limits. |

Plus `process.py`, which makes the process appear as **WebFinderAI.exe** in `nvidia-smi` on Windows
and as **WebFinderAI** in Activity Monitor on a Mac.

### Two engines, one interface

```
                 ┌── GGUFLLM   llama.cpp · CUDA (Windows) or Metal (Mac)
                 │             fast: Qwen2.5-3B Q4_K_M · smart on Mac: Qwen3-4B Q4_K_M
 load_llm() ────►│
                 └── LocalLLM  transformers + bitsandbytes · CUDA only
                               smart on Windows: Qwen3-4B 4-bit NF4
```

Both expose `chat(messages, tools, on_text) → Reply`, so the agent and the console do not care
which one runs. The engine is picked from the model folder (`.gguf` → llama.cpp), and the device
automatically: **Metal** on Apple Silicon, **CUDA** with an NVIDIA GPU, otherwise CPU (`--device` overrides).

## What happens when you ask a question

```
"who won the 2026 FIFA World Cup?"
   │
   ▼
Agent adds it to the conversation ──► LLM (step 1) sees: instructions + tool list + question
   │
   │  model replies:  <tool_call>{"name":"web_search","arguments":{"query":"2026 FIFA World Cup winner"}}</tool_call>
   ▼
Tools: web_search
   ├─ asks 4 search engines at once, keeps the first good list (≈1–3 s)
   ├─ numbers the results [1]…[5]
   └─ reads the top result's page (snippets can be out of date)
   │
   ▼
Agent feeds the results back ──► LLM (step 2), reusing the already-processed prompt
   │
   │  model replies: "Spain won … 1-0 in extra time [2]."
   ▼
Agent tidies citations, picks the cited sources ──► Console shows the answer + 📚 sources
```

Most questions take 2 model calls and 1 tool call: about 2–10 seconds on the fast engine.

## Tech stack

| Area | Technology | Used for |
|---|---|---|
| Language | **Python 3.11** | everything |
| Fast inference | **llama.cpp** via **llama-cpp-python** (0.3.4 CUDA 12.4 build on Windows, 0.3.19 Metal build on macOS) | runs the GGUF models on the GPU, prompt-prefix caching |
| Smart inference (Windows) | **PyTorch 2.6** (CUDA 12.4) · **transformers 5** · **bitsandbytes** · accelerate | runs Qwen3-4B in 4-bit NF4 (on a Mac, Qwen3-4B runs as GGUF through llama.cpp) |
| Models | **Qwen2.5-3B-Instruct** (GGUF Q4_K_M) · **Qwen3-4B-Instruct-2507** (4-bit NF4 on Windows, GGUF Q4_K_M on Mac) | the LLMs, with native tool calling |
| Prompting | **Jinja2** (sandboxed) | renders each model's own chat template with the tool schemas |
| Web search | **ddgs** | Google / Bing / Yahoo / DuckDuckGo results, no API key |
| HTTP | **httpx** | page downloads with SSRF checks, redirects, size limits |
| Page reading | **trafilatura** | extracts a page's main text, drops menus and scripts |
| Model download | **Hugging Face Hub** API + httpx | resumable downloads, SHA-256 verified |
| Console UI | **rich** · **prompt_toolkit** | colours, panels, tables, Markdown, live streaming, completion, history |
| GPU monitoring | **nvidia-smi** · Windows GPU performance counters · macOS `sysctl` / `system_profiler` | GPU and memory facts in the `gpu` command |
| Quality | **pytest** (63 tests) · **ruff** · **GitHub Actions** (Linux + Apple Silicon macOS) | fake model + fake internet tests, lint, CI |
| Packaging | **uv** · setuptools entry point | the `webfinderai` command |

## Requirements (minimum GPU)

### Windows (NVIDIA)

| | Minimum | Recommended (tested) |
|---|---|---|
| GPU | NVIDIA with **4 GB** VRAM (fast mode) | NVIDIA with **6 GB+** VRAM, e.g. RTX 3060 Laptop |
| GPU memory used | fast ~2.7 GB · smart ~4.2 GB (whole process, measured) | |
| `--smart` mode | **6 GB** VRAM | 6 GB+ |
| GPU architecture | compute capability 5.0+ (Maxwell or newer; llama.cpp CUDA) | 7.5+ (RTX 20 series or newer) |
| NVIDIA driver | supports CUDA 12.4 (R550 / 551.xx or newer) | latest Game Ready / Studio driver |
| OS | Windows 10 or 11, 64-bit | Windows 11 |
| Python | 3.11 (the prebuilt llama.cpp CUDA wheel is for 3.11) | 3.11 |
| System RAM | 8 GB | 16 GB |
| Disk | ~8.5 GB: Python environment 6.2 GB (mostly PyTorch + CUDA libraries) + fast model 2.1 GB | ~11 GB with the smart model (+2.65 GB) |
| Internet | needed for web tools and the first model download | |

- Only tested on an **RTX 3060 Laptop GPU (6 GB, driver 560.70)**. The other rows follow from
  the measured memory use and the libraries' own requirements, not from tests on other GPUs.
- **Less than 4 GB VRAM:** start with a shorter context, `webfinderai --context 4096`, which
  shrinks the working memory. Some layers could also be kept on the CPU (not implemented).
- **No NVIDIA GPU:** `webfinderai --device cpu` runs on the processor, but expect a few tokens
  per second (not tested).
- No separate CUDA Toolkit install is needed: llama.cpp uses the CUDA runtime files that come with PyTorch.

### macOS (Apple Silicon)

| | Minimum | Recommended |
|---|---|---|
| Mac | Apple Silicon **M1** or newer (Intel Macs are not supported) | M2 / M3 / M4 |
| Memory (shared by CPU and GPU) | **8 GB** (fast model) | **16 GB** (both models comfortably) |
| macOS | 11 Big Sur or newer | latest |
| Tools | [uv](https://docs.astral.sh/uv/) (`brew install uv`) | |
| Disk | ~3 GB: Python environment under 1 GB (no PyTorch needed on a Mac) + fast model 2.1 GB | ~5.5 GB with the smart model (+2.5 GB) |

On a Mac both models run through llama.cpp on the GPU with **Metal**, so `--smart` is fast too.
The Mac version has not been run on a real Mac by the author yet: the code paths are covered by
tests that run on GitHub's Apple Silicon runners, but speeds below are estimates.

## Two models: fast or smart

Measured on Windows with an RTX 3060 Laptop GPU (6 GB):

| | **Fast** (default) | **Smart** (`--smart`) |
|---|---|---|
| Model | Qwen2.5-3B-Instruct, GGUF Q4_K_M (2.1 GB) | Qwen3-4B-Instruct-2507, 4-bit NF4 (2.65 GB) |
| Engine | llama.cpp | PyTorch + transformers + bitsandbytes |
| Generation speed | **55–90 tokens/s** | ~8–14 tokens/s |
| Typical web question | **2–10 s** | 20–45 s |
| Load time | 1–3 s | 9–13 s |
| GPU memory (whole process) | ~2.7 GB | ~4.2 GB |
| Reading pages | good; can misread tricky wording | more careful |

On an Apple Silicon Mac both use llama.cpp + Metal; estimated for an M3 with 16 GB (not measured):
fast ~30–45 tokens/s, smart (Qwen3-4B GGUF, 2.5 GB) ~25–35 tokens/s. A fanless MacBook Air may
slow down a little during long sessions as it warms up.

Example of the difference: asked for the latest stable Kubernetes version, both read the
official page listing "1.38, 1.37, 1.36" and "the upcoming 1.39 release". The smart model
answered 1.38 (correct); the fast model said 1.39.

## Quick start (macOS, Apple Silicon)

```bash
brew install uv                      # once, if you don't have uv
git clone https://github.com/Raunak12312/WebFinderAI.git
cd WebFinderAI
bash scripts/setup_mac.sh --smart    # environment + Metal llama.cpp + both models (~4.6 GB)
```

The script checks for an Apple Silicon Mac, installs the official prebuilt Metal build of
llama-cpp-python (SHA-256 checked, no compiler needed), confirms Metal works, downloads the
models and adds the `webfinderai` command to `~/.local/bin`. Then, in a new Terminal window:

```bash
webfinderai            # fast
webfinderai --smart    # smart (Qwen3-4B, also on the GPU)
```

## Quick start (Windows)

```powershell
git clone https://github.com/Raunak12312/WebFinderAI.git
cd WebFinderAI
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv\Scripts\python.exe "llama-cpp-python @ https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.4-cu124/llama_cpp_python-0.3.4-cp311-cp311-win_amd64.whl"
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"

.venv\Scripts\python.exe scripts\download_model.py                        # fast model, 2.1 GB
.venv\Scripts\python.exe scripts\download_model.py --model qwen3-4b-bnb   # optional smart model, 2.65 GB

.venv\Scripts\webfinderai.exe            # fast
.venv\Scripts\webfinderai.exe --smart    # smart
```

**Start it from any folder** by typing just `webfinderai`: copy the launcher into a `bin`
folder and put that folder on your user PATH (then open a new terminal):

```powershell
New-Item -ItemType Directory -Force bin | Out-Null
Copy-Item .venv\Scripts\webfinderai.exe bin\
$user = [Environment]::GetEnvironmentVariable("Path", "User")
[Environment]::SetEnvironmentVariable("Path", "$user;$PWD\bin", "User")
```

Only the launcher goes on PATH, not the project's `python.exe`, so other Python installs are unaffected.

- Downloads resume after interruptions and are checked against Hugging Face's SHA-256. If they
  keep failing, add `--ipv4` (on some connections IPv6 to huggingface.co drops connections).
- `webfinderai --ask "question"` answers one question and exits; `webfinderai --help` lists all
  options (`--smart`, `--context`, `--max-steps`, `--ipv4`, `--device`…).

## Console commands

All commands are listed when the console starts.

| Command | What it does |
|---|---|
| *(just type)* / `ask` | Ask anything; the model searches when it needs to |
| `new` | Start a new conversation |
| `search <query>` | Raw web results, without the AI |
| `read <url>` | A page's main text, without the AI |
| `sources` | Every page used in this conversation |
| `tools` | The tools the model can call |
| `model` | Model, engine, context, load time |
| `gpu` | GPU, process name, PID, memory (Windows: GPU memory of this process; Mac: unified memory) |
| `bench` | Generation speed in tokens/s |
| `history` | Questions in this session with timings |
| `clear`, `help` | Clear the screen, show the commands again |
| `bye` | Unload the model from the GPU and leave |

Tab completes commands, ↑ recalls history, Ctrl+C stops an answer, and the cursor is a solid
block. The console looks the same in Windows Terminal, Command Prompt and Windows PowerShell
(in the classic console, symbols its font lacks get fallbacks, e.g. `»` for `❯`).

## Safety

The model chooses which URLs to open, so web access is locked down:

- read-only HTTP GET, **http/https only**
- hosts must resolve to **public addresses**. localhost, private networks (192.168.x.x,
  10.x.x.x…), link-local and cloud-metadata addresses (169.254.169.254) are blocked, **checked
  again on every redirect**
- page size (2 MB) and time limits; only text is read
- no file access, no command execution; the calculator parses arithmetic without `eval`
- models load **offline** from `models/`; the chat template is rendered in a Jinja sandbox and
  transformers' downloadable "hub kernels" are disabled (no remote code)

## Design decisions

| Decision | Why |
|---|---|
| Model **inside the app**, not a server (e.g. Ollama) | `nvidia-smi` shows WebFinderAI.exe; one process to start and stop |
| llama.cpp for the default engine | ~7× faster than bitsandbytes 4-bit on the same GPU (55–90 vs 8–14 tok/s) |
| Tool calling through the model's **own chat template** | uses the exact format the model was trained on |
| Read the top search result automatically | search snippets can be out of date (the Kubernetes snippet said 1.37, the page said 1.38) |
| Citation reminder at the end of each tool result | measured on 6 questions: 3/6 answers cited without it, 6/6 with it |
| "Check the web first" retry | small models like to answer facts from memory and get them wrong |
| Strict URL checks | the model chooses URLs, so it must not reach private networks |
| Offline model loading, sandboxed template, no remote code | nothing is downloaded or executed at start-up |
| Fake model + fake internet in tests | 53 tests run in under a second with no GPU, network or model (works on GitHub CI) |

## Project layout

| Path | |
|---|---|
| `webfinder/console.py` | The interactive console |
| `webfinder/agent.py` | Agent loop, system prompt, check-the-web retry, citation clean-up |
| `webfinder/llm.py` | Both engines (llama.cpp and transformers), chat template, streaming, tool-call parsing |
| `webfinder/tools.py` | web_search (+ top page), fetch_page, wikipedia, calculator, current_time, sources |
| `webfinder/net.py` | Safe fetching: URL checks, private-address blocking, redirects, size limits |
| `webfinder/process.py` | Runs the app as `WebFinderAI.exe` (Windows) / `WebFinderAI` (macOS) so monitors show its name |
| `scripts/download_model.py` | Resumable, SHA-256-checked model downloads |
| `scripts/setup_mac.sh` | One-command setup on an Apple Silicon Mac |
| `tests/` | 63 tests with a scripted fake model and a fake internet (also run on macOS in CI) |

## Limitations

- These are small models: they can misread pages or mix up details (see the Kubernetes example).
  The sources are always shown so you can check; use `--smart` when accuracy matters more than speed.
- Web search uses the `ddgs` library, which queries search engines' public pages; engines can
  rate-limit or change. Set `WEBFINDERAI_SEARCH_ENGINES=bing,google` to choose engines.
- Pages that need JavaScript or a login cannot be read.
- Supported: Windows with an NVIDIA GPU, and Apple Silicon Macs. Linux should work with a
  llama.cpp CUDA build but is not packaged or tested.

## License

MIT. Qwen2.5-3B-Instruct is released by the Qwen team under the Qwen Research License (see
`models/qwen2.5-3b-instruct-gguf/LICENSE`, it restricts commercial use); Qwen3-4B-Instruct-2507
is Apache-2.0 (4-bit version by Unsloth). Models are downloaded by the user and not stored in this repository.
