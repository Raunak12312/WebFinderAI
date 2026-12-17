# ✦ WebFinderAI

**A local AI model on your own GPU that can search and read the web.** Ask a question; the model
decides when it needs the internet, calls tools (web search, read a page, Wikipedia, calculator,
clock), reads the results and answers **with numbered sources**, usually in **2–10 seconds**.
The model runs inside the app's own process on a 6 GB laptop GPU: no cloud AI and no API keys.

![CI](https://github.com/Raunak12312/WebFinderAI/actions/workflows/ci.yml/badge.svg)
![Model](https://img.shields.io/badge/model-Qwen2.5--3B%20GGUF%20%7C%20Qwen3--4B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

```
🌐 webfinderai ❯ who won the 2026 FIFA World Cup?
  🔎 web_search  query=2026 FIFA World Cup winner  max_results=5
      ✓ 5 results · read [1]  2.5 s
╭─ 🤖 WebFinderAI ─────────────────────────────────────────────────────────────────────╮
│  Spain won the 2026 FIFA World Cup, beating Argentina 1-0 in extra time [2].         │
╰────────────────────────── 🔧 1 tool call · 60 tokens · ⚡ 52.9 tok/s · ⌛ 3.7 s ─╯
📚 Sources
  [2]  2026 FIFA World Cup - Wikipedia
       https://en.wikipedia.org/wiki/2026_FIFA_World_Cup
```

## Two models: fast or smart

| | **Fast** (default) | **Smart** (`--smart`) |
|---|---|---|
| Model | Qwen2.5-3B-Instruct, GGUF Q4_K_M (2.1 GB) | Qwen3-4B-Instruct-2507, 4-bit NF4 (2.65 GB) |
| Engine | llama.cpp (llama-cpp-python, CUDA) | PyTorch + transformers + bitsandbytes |
| Generation speed | **55–90 tokens/s** | ~8–14 tokens/s |
| Typical web question | **2–10 s** | 20–45 s |
| Load time | 1–3 s | 9–13 s |
| GPU memory (whole process) | ~2.7 GB | ~4.2 GB |
| Reading pages | good; can misread tricky wording | more careful |

Measured on an RTX 3060 Laptop GPU (6 GB). Example of the difference: asked for the latest
stable Kubernetes version, both read the official page listing "1.38, 1.37, 1.36" and "the
upcoming 1.39 release". The smart model answered 1.38 (correct); the fast model said 1.39.

## How it works

```
 you ──► WebFinderAI.exe (one process on the GPU)
           │
           ├─ the model (llama.cpp or transformers, loaded in this process)
           │     │  answers, or asks for a tool:  <tool_call>{"name": "web_search", ...}</tool_call>
           │     ▼
           ├─ agent loop: run the tool ─► give the result back ─► repeat (max 6 model calls)
           │
           └─ tools ── web_search  (Google / Bing / Yahoo / DuckDuckGo asked at once, first good answer wins,
                    │               and the top result's page is read automatically)
                    ├─ fetch_page  (download a page, extract the main text with trafilatura)
                    ├─ wikipedia   (article summary through the Wikipedia API)
                    ├─ calculator  (safe arithmetic, no eval)
                    └─ current_time
```

What makes the answers reliable:

- **In-process model:** `nvidia-smi` shows the GPU process by the app's name, **WebFinderAI.exe**.
- **Reads the page, not just snippets:** search snippets are often out of date (the Kubernetes
  snippet still said 1.37 while the page said 1.38), so web_search also reads the top result.
- **Checks before it answers:** if the model answers a factual question without any tool, it is
  sent back once to check the web. Greetings and small talk are exempt.
- **Citations:** web results are numbered and every result ends with a reminder to cite. On 6
  test questions, 3/6 answers were cited without the reminder and 6/6 with it. If an answer
  still has no `[n]`, the console lists the pages it was based on. Citation slips (`[n2]`,
  leading or repeated numbers, URL lists at the end) are tidied up.
- **Fast follow-ups:** llama.cpp reuses the already-processed part of the conversation, so each
  agent step only processes the new text.
- **Streaming and Ctrl+C:** tool calls appear live, the answer streams in, and Ctrl+C stops an
  answer without breaking the conversation.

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

## Quick start (Windows)

```powershell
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

- llama.cpp's CUDA build uses the CUDA runtime that ships with PyTorch, so no separate CUDA install is needed.
- Downloads resume after interruptions and are checked against Hugging Face's SHA-256. If they
  keep failing, add `--ipv4` (on some connections IPv6 to huggingface.co drops connections).
- `webfinderai --ask "question"` answers one question and exits; `webfinderai --help` lists all options.

## Console commands

| Command | What it does |
|---|---|
| *(just type)* / `ask` | Ask anything; the model searches when it needs to |
| `new` | Start a new conversation |
| `search <query>` | Raw web results, without the AI |
| `read <url>` | A page's main text, without the AI |
| `sources` | Every page used in this conversation |
| `tools` | The tools the model can call |
| `model` | Model, engine, context, load time |
| `gpu` | GPU, process name (WebFinderAI.exe), PID, GPU memory of this process |
| `bench` | Generation speed in tokens/s |
| `history` | Questions in this session with timings |
| `clear`, `help` | |
| `bye` | Unload the model from the GPU and leave |

All commands are listed when the console starts. Tab completes commands, ↑ recalls history,
and the cursor is a solid block. The console looks the same in Windows Terminal,
Command Prompt and Windows PowerShell (in the classic console, symbols the font lacks get fallbacks).

## Project layout

| Path | |
|---|---|
| `webfinder/llm.py` | Both engines (llama.cpp and transformers), chat template, streaming, tool-call parsing |
| `webfinder/agent.py` | Agent loop, system prompt, check-the-web retry, citation clean-up |
| `webfinder/tools.py` | web_search (+ top page), fetch_page, wikipedia, calculator, current_time, sources |
| `webfinder/net.py` | Safe fetching: URL checks, private-address blocking, redirects, size limits |
| `webfinder/console.py` | The interactive console |
| `webfinder/process.py` | Runs the app as `WebFinderAI.exe` so `nvidia-smi` shows its name |
| `scripts/download_model.py` | Resumable, SHA-256-checked model downloads |
| `tests/` | 53 tests with a scripted fake model and a fake internet: no GPU, model or network needed |

## Limitations

- These are small models: they can misread pages or mix up details (see the Kubernetes example).
  The sources are always shown so you can check; use `--smart` when accuracy matters more than speed.
- Web search uses the `ddgs` library, which queries search engines' public pages; engines can
  rate-limit or change. Set `WEBFINDERAI_SEARCH_ENGINES=bing,google` to choose engines.
- Pages that need JavaScript or a login cannot be read.

## License

MIT. Qwen2.5-3B-Instruct is released by the Qwen team under the Qwen Research License (see
`models/qwen2.5-3b-instruct-gguf/LICENSE`, it restricts commercial use); Qwen3-4B-Instruct-2507
is Apache-2.0 (4-bit version by Unsloth).
