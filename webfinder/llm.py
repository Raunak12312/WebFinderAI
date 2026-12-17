"""The language model, running inside this process on the GPU.

Two engines, picked by what is in the model folder:

* GGUFLLM (default, fast): llama.cpp through llama-cpp-python with a GGUF file
  (Qwen2.5-3B-Instruct, Q4_K_M). Reuses the cached prompt between agent steps. Runs on NVIDIA GPUs
  (CUDA) and on Apple Silicon Macs (Metal); on a Mac it also runs the smart Qwen3-4B GGUF.
* LocalLLM (smart, Windows/NVIDIA): PyTorch + transformers + bitsandbytes 4-bit (Qwen3-4B-Instruct).

Loading the model in our own process, not in a separate server, is what makes nvidia-smi show
the app's name, WebFinderAI.exe, as the GPU process.

Tool calling: the model's chat template lists the tools; the model answers either with text or
with <tool_call>{"name": ..., "arguments": {...}}</tool_call> blocks, parsed here.
"""

from __future__ import annotations

import inspect
import json
import platform
import queue
import re
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
GGUF_MODEL_DIR = MODELS_DIR / "qwen2.5-3b-instruct-gguf"
BNB_MODEL_DIR = MODELS_DIR / "qwen3-4b-instruct-4bit"
QWEN3_GGUF_DIR = MODELS_DIR / "qwen3-4b-instruct-gguf"  # --smart on a Mac (llama.cpp + Metal)
# the fast GGUF model once its download is complete (a finished .gguf file), else the transformers one
DEFAULT_MODEL_DIR = GGUF_MODEL_DIR if any(GGUF_MODEL_DIR.glob("*.gguf")) else BNB_MODEL_DIR
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*(?:</tool_call>|$)", re.S)
END_TOKENS = ("<|im_end|>", "<|endoftext|>")


@dataclass
class ToolCall:
    name: str
    arguments: dict


@dataclass
class Reply:
    text: str  # what the model said, without tool-call blocks
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0

    @property
    def tokens_per_s(self) -> float:
        return self.completion_tokens / self.seconds if self.seconds > 0 else 0.0


class LLM(Protocol):
    name: str

    def chat(
        self, messages: list[dict], tools: list[dict] | None = None, on_text: Callable[[str], None] | None = None
    ) -> Reply: ...


def _load_call_json(raw: str) -> dict | None:
    """Parse a tool call's JSON, also when the model copied doubled braces ({{"name": ...}})."""
    candidates = [raw]
    if raw.startswith("{{"):
        candidates.append(raw[1:-1] if raw.endswith("}}") else raw[1:])
        candidates.append(raw[1:])
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return None


def parse_tool_calls(text: str) -> tuple[str, list[ToolCall]]:
    """Split model output into visible text and tool calls. Malformed calls are skipped."""
    calls = []
    for match in TOOL_CALL_RE.finditer(text):
        data = _load_call_json(match.group(1))
        if not isinstance(data, dict):
            continue
        name = data.get("name")
        args = data.get("arguments", {})
        if isinstance(args, str):  # some models send arguments as a JSON string
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        if isinstance(name, str) and isinstance(args, dict):
            calls.append(ToolCall(name, args))
    visible = TOOL_CALL_RE.sub("", text)
    for token in END_TOKENS:
        visible = visible.replace(token, "")
    return visible.strip(), calls


class VisibleText:
    """Forwards streamed text to the screen, but holds back tool-call markup."""

    def __init__(self, sink: Callable[[str], None] | None) -> None:
        self.sink = sink
        self.buffer = ""
        self.hidden = False

    def feed(self, chunk: str) -> None:
        if self.sink is None or self.hidden:
            return
        self.buffer += chunk
        if "<tool_call>" in self.buffer:
            before = self.buffer.split("<tool_call>", 1)[0]
            if before:
                self.sink(before)
            self.hidden, self.buffer = True, ""
            return
        # keep a possible partial "<tool_call>" / "<|im_end|>" at the end until we know
        cut = self.buffer.rfind("<")
        safe, self.buffer = (self.buffer, "") if cut == -1 else (self.buffer[:cut], self.buffer[cut:])
        if len(self.buffer) > 12:  # not a tag after all
            safe, self.buffer = safe + self.buffer, ""
        if safe:
            self.sink(safe)

    def close(self) -> None:
        if self.sink and not self.hidden and self.buffer:
            rest = self.buffer
            for token in END_TOKENS:
                rest = rest.replace(token, "")
            if rest:
                self.sink(rest)
        self.buffer = ""


class LocalLLM:
    """Qwen3-4B-Instruct in 4-bit (bitsandbytes NF4) on the CUDA GPU."""

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_MODEL_DIR,
        device: str = "cuda",
        max_new_tokens: int = 1024,
        context: int = 12_288,
        temperature: float = 0.4,  # lower = follows instructions (like citing) more reliably
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()  # keep the console clean: no load progress bars or notices
        hf_logging.disable_progress_bar()

        model_dir = Path(model_dir)
        if not (model_dir / "config.json").exists():
            raise FileNotFoundError(
                f"model not found in {model_dir}. Download it first: python scripts/download_model.py"
            )
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "No CUDA GPU available. Check `nvidia-smi` and that the CUDA build of PyTorch is installed."
            )
        self.torch = torch
        self.name = model_dir.name
        self.display_name = "Qwen3-4B-Instruct" if "qwen3-4b" in self.name.lower() else self.name
        self.max_new_tokens = max_new_tokens
        self.context = context
        self.temperature = temperature
        started = time.perf_counter()
        # Offline: everything comes from model_dir. use_kernels=False stops transformers from
        # downloading optional GPU code ("hub kernels") from the internet at load time.
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            device_map={"": 0} if device == "cuda" else {"": "cpu"},
            dtype=torch.bfloat16,
            local_files_only=True,
            use_kernels=False,
        )
        self.model.eval()
        self.model.generation_config.max_length = None  # we always pass max_new_tokens
        self.device = next(self.model.parameters()).device
        self.load_seconds = time.perf_counter() - started
        self.parameters = self.model.num_parameters()  # counts packed 4-bit weights correctly (4.0 B)
        quant = getattr(self.model.config, "quantization_config", None)
        self.quantization = "4-bit NF4 (bitsandbytes)" if quant else "16-bit"

    @property
    def device_name(self) -> str:
        if self.device.type == "cuda":
            return self.torch.cuda.get_device_name(self.device)
        return "CPU"

    def count_tokens(self, messages: list[dict], tools: list[dict] | None = None) -> int:
        ids = self.tokenizer.apply_chat_template(messages, tools=tools or None, add_generation_prompt=True)
        return len(ids["input_ids"] if isinstance(ids, dict) else ids)

    def chat(
        self, messages: list[dict], tools: list[dict] | None = None, on_text: Callable[[str], None] | None = None
    ) -> Reply:
        from transformers import TextIteratorStreamer

        prompt = self.tokenizer.apply_chat_template(
            messages, tools=tools or None, add_generation_prompt=True, tokenize=False
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        prompt_tokens = int(inputs["input_ids"].shape[1])
        budget = min(self.max_new_tokens, self.context - prompt_tokens)
        if budget < 64:
            raise ContextFull(prompt_tokens, self.context)
        from transformers import StoppingCriteria, StoppingCriteriaList

        stop = threading.Event()

        class StopOnRequest(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs) -> bool:  # noqa: ANN001
                return stop.is_set()

        # a short timeout lets Ctrl+C reach this thread on Windows while waiting for tokens
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=False, timeout=0.2)
        settings = {
            **inputs,
            "max_new_tokens": budget,
            "streamer": streamer,
            "stopping_criteria": StoppingCriteriaList([StopOnRequest()]),
            "do_sample": self.temperature > 0,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if self.temperature > 0:  # Qwen3-Instruct's recommended sampling
            settings |= {"temperature": self.temperature, "top_p": 0.8, "top_k": 20}
        visible = VisibleText(on_text)
        error: list[BaseException] = []

        def generate() -> None:
            try:
                with self.torch.inference_mode():
                    self.model.generate(**settings)
            except BaseException as exc:  # noqa: BLE001 - re-raised in the caller's thread
                error.append(exc)
                streamer.on_finalized_text("", stream_end=True)

        started = time.perf_counter()
        worker = threading.Thread(target=generate, daemon=True)
        worker.start()
        pieces = []
        try:
            while True:
                try:
                    chunk = next(streamer)
                except StopIteration:
                    break
                except queue.Empty:
                    if not worker.is_alive() and streamer.text_queue.empty():
                        break
                    continue
                pieces.append(chunk)
                visible.feed(chunk)
        except KeyboardInterrupt:
            stop.set()  # Ctrl+C: let generation finish its current step, then give up
            worker.join(timeout=30)
            raise
        worker.join()
        seconds = time.perf_counter() - started
        visible.close()
        if error:
            raise error[0]
        raw = "".join(pieces)
        text, calls = parse_tool_calls(raw)
        completion_tokens = len(self.tokenizer(raw, add_special_tokens=False)["input_ids"])
        return Reply(text, calls, prompt_tokens, completion_tokens, seconds)

    def memory_mib(self) -> tuple[float, float]:
        if self.device.type != "cuda":
            return 0.0, 0.0
        return (
            self.torch.cuda.memory_allocated(self.device) / 2**20,
            self.torch.cuda.memory_reserved(self.device) / 2**20,
        )


class ContextFull(RuntimeError):
    def __init__(self, used: int, limit: int) -> None:
        super().__init__(f"the conversation is too long ({used} of {limit} tokens); type 'new' to start over")


# ------------------------------------------------------------------ llama.cpp engine (fast)


def _add_cuda_dll_dir() -> None:
    """llama.cpp's CUDA build needs the CUDA runtime DLLs. PyTorch ships them in torch/lib, so use
    those instead of asking for a separate CUDA install (Windows only)."""
    import importlib.util
    import os

    if os.name != "nt":
        return
    spec = importlib.util.find_spec("torch")
    if spec and spec.submodule_search_locations:
        lib = Path(next(iter(spec.submodule_search_locations))) / "lib"
        if lib.is_dir():
            # llama-cpp loads llama.dll with the classic search order, which only looks at PATH;
            # also register the folder (and keep the handle, or Windows forgets it).
            os.environ["PATH"] = str(lib) + os.pathsep + os.environ.get("PATH", "")
            _DLL_DIRECTORIES.append(os.add_dll_directory(str(lib)))


_DLL_DIRECTORIES: list = []
_LOG_CALLBACK: list = []  # keeps the ctypes callback alive


def _quiet_llama_logs(llama_cpp) -> None:  # noqa: ANN001
    """Stop llama.cpp from printing its load-time log lines into the console."""
    if _LOG_CALLBACK:
        return
    import ctypes

    @llama_cpp.llama_log_callback
    def ignore(level, text, user_data) -> None:  # noqa: ANN001
        return None

    _LOG_CALLBACK.append(ignore)
    llama_cpp.llama_log_set(ignore, ctypes.c_void_p(0))


def pretty_model_name(name: str) -> str:
    """'qwen2.5-3b-instruct' -> 'Qwen2.5-3B-Instruct'."""
    parts = []
    for part in name.split("-"):
        if re.fullmatch(r"\d+(\.\d+)?[bm]", part, re.I):
            parts.append(part.upper())
        else:
            parts.append(part[:1].upper() + part[1:])
    return "-".join(parts)


def render_chat_template(template: str, messages: list[dict], tools: list[dict] | None) -> str:
    """Render the model's own Jinja chat template (stored in the GGUF file) in a sandbox."""
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(message: str) -> None:
        raise ValueError(message)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda value, indent=None: json.dumps(value, ensure_ascii=False, indent=indent)
    env.globals["raise_exception"] = raise_exception
    return env.from_string(template).render(messages=messages, tools=tools or None, add_generation_prompt=True)


class GGUFLLM:
    """A GGUF model on the GPU through llama.cpp: CUDA on NVIDIA, Metal on Apple Silicon Macs."""

    def __init__(
        self,
        model_dir: str | Path = GGUF_MODEL_DIR,
        device: str = "auto",
        max_new_tokens: int = 1024,
        context: int = 12_288,
        temperature: float = 0.4,  # lower = follows instructions (like citing) more reliably
    ) -> None:
        path = Path(model_dir)
        files = [path] if path.suffix == ".gguf" else sorted(path.glob("*.gguf"))
        if not files:
            raise FileNotFoundError(f"no .gguf model in {path}. Download it: python scripts/download_model.py")
        device = resolve_device(device)
        _add_cuda_dll_dir()
        import llama_cpp

        _quiet_llama_logs(llama_cpp)
        on_gpu = device in ("cuda", "metal")
        if on_gpu and not llama_cpp.llama_supports_gpu_offload():
            wheel = "the Metal wheel (see README, macOS)" if device == "metal" else "the CUDA wheel (see README)"
            raise RuntimeError(f"this llama-cpp-python build has no GPU support; install {wheel}")
        settings = {
            "model_path": str(files[0]),
            "n_gpu_layers": -1 if on_gpu else 0,  # every layer on the GPU
            "n_ctx": context,
            "n_batch": 512,
            "verbose": False,
        }
        if "flash_attn" in inspect.signature(llama_cpp.Llama.__init__).parameters:  # renamed in newer versions
            settings["flash_attn"] = on_gpu
        started = time.perf_counter()
        self.llama = llama_cpp.Llama(**settings)
        self.load_seconds = time.perf_counter() - started
        # The template embedded in this GGUF shows the call format as {{"name": ...}}, which the
        # model then copies; show it with single braces, as in the original Qwen template.
        self.template = (
            self.llama.metadata.get("tokenizer.chat_template", "")
            .replace(
                '{{\\"name\\": <function-name>, \\"arguments\\": <args-json-object>}}',
                '{\\"name\\": <function-name>, \\"arguments\\": <args-json-object>}',
            )
            .replace(
                '{{"name": <function-name>, "arguments": <args-json-object>}}',
                '{"name": <function-name>, "arguments": <args-json-object>}',
            )
        )
        if "tool_call" not in self.template:
            raise RuntimeError(f"{files[0].name} has no tool-calling chat template")
        self.file = files[0]
        self.name = files[0].stem
        self.display_name = pretty_model_name(self.llama.metadata.get("general.name", self.name))
        self.quantization = f"GGUF {self._quant_label()} (llama.cpp)"
        self.parameters = self._count_parameters()
        self.max_new_tokens = max_new_tokens
        self.context = context
        self.temperature = temperature
        self.device_type = device

    def _quant_label(self) -> str:
        match = re.search(r"(q\d_k_[sml]|q\d_\d|q\d_k|f16|bf16)", self.file.stem, re.I)
        return match.group(1).upper() if match else "quantized"

    def _count_parameters(self) -> int:
        try:
            import llama_cpp

            return int(llama_cpp.llama_model_n_params(self.llama.model))
        except Exception:  # noqa: BLE001 - only used for display
            return 0

    @property
    def device_name(self) -> str:
        if self.device_type == "metal":
            return f"{apple_chip_name()} GPU (Metal)"
        if self.device_type != "cuda":
            return "CPU"
        try:
            import torch

            return torch.cuda.get_device_name(0)
        except Exception:  # noqa: BLE001
            return "CUDA GPU"

    def memory_mib(self) -> tuple[float, float]:
        return 0.0, 0.0  # llama.cpp manages its own GPU memory; the console reads OS counters

    def chat(
        self, messages: list[dict], tools: list[dict] | None = None, on_text: Callable[[str], None] | None = None
    ) -> Reply:
        prompt = render_chat_template(self.template, messages, tools)
        prompt_tokens = len(self.llama.tokenize(prompt.encode("utf-8"), add_bos=False, special=True))
        budget = min(self.max_new_tokens, self.context - prompt_tokens)
        if budget < 64:
            raise ContextFull(prompt_tokens, self.context)
        sampling = (
            {"temperature": self.temperature, "top_p": 0.8, "top_k": 20, "repeat_penalty": 1.05}
            if self.temperature > 0
            else {"temperature": 0.0, "top_k": 1}
        )
        visible = VisibleText(on_text)
        pieces: list[str] = []
        completion_tokens = 0
        started = time.perf_counter()
        stream = self.llama.create_completion(prompt, max_tokens=budget, stop=list(END_TOKENS), stream=True, **sampling)
        try:
            for chunk in stream:
                text = chunk["choices"][0]["text"]
                completion_tokens += 1
                pieces.append(text)
                visible.feed(text)
        finally:
            stream.close()  # also on Ctrl+C: stop generating
        seconds = time.perf_counter() - started
        visible.close()
        text, calls = parse_tool_calls("".join(pieces))
        return Reply(text, calls, prompt_tokens, completion_tokens, seconds)


def load_llm(model_dir: str | Path = DEFAULT_MODEL_DIR, **kwargs) -> LLM:
    """Pick the engine from the folder: a .gguf file -> llama.cpp, otherwise transformers."""
    path = Path(model_dir)
    if path.suffix == ".gguf" or any(path.glob("*.gguf")):
        return GGUFLLM(path, **kwargs)
    if sys.platform == "darwin":
        raise RuntimeError(
            f"{path.name} needs the transformers + bitsandbytes engine, which requires an NVIDIA GPU. "
            "On a Mac use the GGUF models: python scripts/download_model.py --model qwen3-4b-gguf"
        )
    return LocalLLM(path, **{**kwargs, "device": resolve_device(kwargs.get("device", "auto"))})


# ------------------------------------------------------------------ devices and model choice


def is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64"


def resolve_device(name: str = "auto") -> str:
    """'auto' -> 'metal' on Apple Silicon Macs, 'cuda' when an NVIDIA GPU is usable, else 'cpu'."""
    if name not in ("auto", "cuda", "metal", "cpu"):
        raise ValueError(f"device must be auto, cuda, metal or cpu, not {name!r}")
    if name != "auto":
        if name == "metal" and not is_apple_silicon():
            raise RuntimeError("Metal needs a Mac with Apple Silicon (M1/M2/M3/M4)")
        return name
    if is_apple_silicon():
        return "metal"
    if sys.platform == "darwin":
        return "cpu"  # Intel Macs: no CUDA, and llama.cpp's Metal support targets Apple Silicon
    return "cuda" if _nvidia_gpu_present() else "cpu"


def _nvidia_gpu_present() -> bool:
    import shutil

    return shutil.which("nvidia-smi") is not None


def apple_chip_name() -> str:
    """'Apple M3' on an M3 Mac (from sysctl), or a generic name."""
    import subprocess

    try:
        out = subprocess.run(  # noqa: S603 - fixed command
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5
        ).stdout.strip()
        return out or "Apple Silicon"
    except (OSError, subprocess.SubprocessError):
        return "Apple Silicon"


def smart_model_dir() -> Path:
    """The --smart model: Qwen3-4B as GGUF on a Mac (llama.cpp + Metal), 4-bit transformers elsewhere."""
    # (Windows keeps the transformers version: its prebuilt llama.cpp CUDA wheel predates Qwen3.)
    return QWEN3_GGUF_DIR if sys.platform == "darwin" else BNB_MODEL_DIR
