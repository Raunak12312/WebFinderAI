"""WebFinderAI console: chat with a local AI model that can search and read the web.

    webfinderai                      (after `pip install -e .`, from any folder once bin\ is on PATH)
    python -m webfinder        (same thing)
    webfinderai --ask "question"     (one question, then exit)

The model is loaded onto the GPU once and stays there while the console is open; nvidia-smi
shows the process as WebFinderAI.exe. Tool calls appear live while the model works.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text

from webfinder import APP_NAME, __version__
from webfinder.agent import Agent, Answer, Events, ToolRun
from webfinder.net import make_client
from webfinder.tools import CITE_HINT, Sources, ToolContext, default_tools

# ------------------------------------------------------------------ terminal helpers


def enable_windows_vt() -> bool:
    """Turn on ANSI colours in the classic Windows console (cmd.exe, Windows PowerShell).

    Windows Terminal does this already; without it rich falls back to 16 colours.
    """
    if os.name != "nt":
        return False
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        ok = False
        for std_handle in (-11, -12):  # stdout, stderr
            handle = kernel32.GetStdHandle(std_handle)
            mode = ctypes.c_uint32()
            if handle and kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                ok = bool(kernel32.SetConsoleMode(handle, mode.value | 0x0004)) or ok
        return ok
    except (AttributeError, OSError):
        return False


def is_classic_console() -> bool:
    """True in the classic Windows console window, False in Windows Terminal, VS Code and others."""
    return os.name == "nt" and not (os.environ.get("WT_SESSION") or os.environ.get("TERM_PROGRAM"))


def glyph(symbol: str) -> str:
    """Emoji and symbols are drawn two cells wide in the classic console: give them room."""
    return symbol + " " if is_classic_console() else symbol


# ------------------------------------------------------------------ look and feel

LOGO = {
    "W": ["█   █", "█   █", "█ █ █", "██ ██", "█   █"],
    "E": ["████", "█   ", "███ ", "█   ", "████"],
    "B": ["███ ", "█  █", "███ ", "█  █", "███ "],
    "F": ["████", "█   ", "███ ", "█   ", "█   "],
    "I": ["███", " █ ", " █ ", " █ ", "███"],
    "N": ["█   █", "██  █", "█ █ █", "█  ██", "█   █"],
    "D": ["███ ", "█  █", "█  █", "█  █", "███ "],
    "R": ["███ ", "█  █", "███ ", "█ █ ", "█  █"],
    "A": [" ██ ", "█  █", "████", "█  █", "█  █"],
    " ": ["  ", "  ", "  ", "  ", "  "],
}
LOGO_TEXT = "WEBFINDER AI"
LOGO_COLOURS = [
    "#00ffaf",
    "#00f0c8",
    "#00e1e1",
    "#00c8f5",
    "#00afff",
    "#2896ff",
    "#5f87ff",
    "#8778ff",
    "#a064ff",
    "#000000",
    "#d75fff",
    "#ff5fd7",
]

COMMANDS: dict[str, tuple[str, str]] = {
    # name: (what it does, example)
    "ask": (
        "Ask anything; the model searches the web when it needs to (or just type)",
        "ask latest Kubernetes release",
    ),
    "new": ("Start a new conversation (forget the previous questions and sources)", "new"),
    "search": ("Raw web search results, without the AI", "search rtx 3060 laptop tdp"),
    "read": ("Read a web page's main text, without the AI", "read https://kubernetes.io/releases/"),
    "sources": ("Every web page used in this conversation", "sources"),
    "tools": ("The tools the model can call", "tools"),
    "model": ("The AI model: size, quantization, context, load time", "model"),
    "gpu": ("GPU, process name, PID and memory used by WebFinderAI", "gpu"),
    "bench": ("Measure generation speed in tokens per second", "bench"),
    "history": ("Questions asked in this session, with timings", "history"),
    "clear": ("Clear the screen", "clear"),
    "help": ("Show this list", "help"),
    "bye": ("Unload the model from the GPU and leave", "bye"),
}


EXIT_WORDS = ("bye", "quit", "exit")  # "bye" is the documented one; the others still work


def logo() -> Text:
    text = Text()
    for row in range(5):
        for i, ch in enumerate(LOGO_TEXT):
            text.append(LOGO[ch][row] + " ", style=f"bold {LOGO_COLOURS[i]}")
        text.append("\n")
    text.rstrip()
    return text


def short(value: object, width: int = 60) -> str:
    text = str(value).replace("\n", " ")
    return text if len(text) <= width else text[: width - 1] + "…"


def describe_args(args: dict) -> str:
    return "  ".join(f"{k}={short(v, 70)!s}" for k, v in args.items())


# ------------------------------------------------------------------ GPU readings


def nvidia_smi() -> dict[str, str]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {}
    fields = ["memory.used", "memory.total", "utilization.gpu", "temperature.gpu", "power.draw"]
    try:
        out = subprocess.run(  # noqa: S603 (fixed arguments)
            [exe, f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        return {}
    return dict(zip(fields, (v.strip() for v in out.split(",")), strict=False))


def windows_process_gpu_mib(pid: int) -> float | None:
    """This process's dedicated GPU memory from Windows' counters (nvidia-smi shows N/A under WDDM)."""
    if os.name != "nt":
        return None
    script = (
        f"(Get-Counter '\\GPU Process Memory(pid_{pid}_*)\\Dedicated Usage' -ErrorAction SilentlyContinue)"
        ".CounterSamples | Measure-Object CookedValue -Sum | % Sum"
    )
    try:
        out = subprocess.run(  # noqa: S603
            [shutil.which("powershell") or "powershell.exe", "-NoProfile", "-Command", script],
            capture_output=True,
            text=True,
            timeout=15,
        ).stdout.strip()
        return float(out) / 2**20 if out else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def mac_memory_info(pid: int, run=subprocess.run) -> dict[str, str]:
    """GPU and memory facts on an Apple Silicon Mac. CPU and GPU share one pool of memory there,
    so the model's weights count towards this process's memory."""
    info: dict[str, str] = {}

    def sysctl(key: str) -> str:
        try:
            return run(["/usr/sbin/sysctl", "-n", key], capture_output=True, text=True, timeout=5).stdout.strip()  # noqa: S603
        except (OSError, subprocess.SubprocessError):
            return ""

    total = sysctl("hw.memsize")
    if total.isdigit():
        info["Unified memory"] = f"{int(total) / 2**30:.0f} GB shared by CPU and GPU"
    try:
        rss_kib = run(["/bin/ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, timeout=5).stdout  # noqa: S603
        if rss_kib.strip().isdigit():
            info["This process"] = f"[bold green3]{int(rss_kib) / 1024:,.0f} MiB[/] (model + app, unified memory)"
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        profile = run(
            ["/usr/sbin/system_profiler", "SPDisplaysDataType", "-json"], capture_output=True, text=True, timeout=15
        ).stdout  # noqa: S603, S607
        gpus = json.loads(profile or "{}").get("SPDisplaysDataType") or []
        if gpus and gpus[0].get("sppci_cores"):
            info["GPU cores"] = str(gpus[0]["sppci_cores"])
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return info


# ------------------------------------------------------------------ live view of one question


class AskView:
    """What the screen shows while the agent works: tool calls, then the streamed answer."""

    def __init__(self, tool_icons: dict[str, str]) -> None:
        self.icons = tool_icons
        self.steps: list[Text] = []
        self.answer = ""
        self.status = "thinking…"
        self.pending: str | None = None

    def on_thinking(self, step: int) -> None:
        self.answer = ""  # a draft the agent sent back for checking is not the answer
        self.status = "thinking…" if step == 1 else f"checking the web… (step {step})"

    def on_text(self, chunk: str) -> None:
        self.answer += chunk

    def on_tool_start(self, name: str, args: dict) -> None:
        if self.answer.strip():  # the model said something before calling a tool: keep it as a note
            self.steps.append(Text(f"  {short(self.answer.strip(), 100)}", style="grey50 italic"))
        self.answer = ""
        self.pending = f"{glyph(self.icons.get(name, '⚙'))} {name}  {describe_args(args)}"
        self.status = f"running {name}…"

    def on_tool_end(self, run: ToolRun) -> None:
        mark, style = ("✓", "green3") if run.ok else ("✗", "red3")
        line = Text.assemble(
            ("  ", ""),
            (f"{glyph(self.icons.get(run.name, '⚙'))} {run.name}", "bold cyan"),
            (f"  {describe_args(run.arguments)}", "grey62"),
            (f"\n      {mark} {short(run.summary, 90)}", style),
            (f"  {run.seconds:.1f} s", "grey50"),
        )
        self.steps.append(line)
        self.pending = None
        self.status = "thinking…"

    def render(self) -> Group:
        parts: list = list(self.steps)
        if self.pending:
            parts.append(Spinner("dots", text=Text(f" {self.pending}", style="cyan"), style="cyan"))
        if self.answer.strip():
            parts.append(Panel(Markdown(self.answer), border_style="#00afff", box=box.ROUNDED, padding=(0, 1)))
        elif not self.pending:
            parts.append(Spinner("dots", text=Text(f" {self.status}", style="grey62"), style="#00afff"))
        return Group(*parts)


# ------------------------------------------------------------------ the app


class App:
    def __init__(self, agent: Agent, console: Console) -> None:
        self.agent = agent
        self.llm = agent.llm
        self.console = console
        self.history: list[dict] = []

    # ----------------------------------------------------------- dispatch

    def handle(self, line: str) -> bool:
        """Run one command line. Returns False when the user wants to quit."""
        line = line.strip()
        if not line:
            return True
        first = line.split(maxsplit=1)[0].lower()
        rest = line[len(first) :].strip()
        if first in EXIT_WORDS:
            return False
        try:
            if first == "ask":
                self.cmd_ask(rest)
            elif first in COMMANDS and first != "ask":
                getattr(self, f"cmd_{first}")(rest)
            else:
                self.cmd_ask(line)  # anything else is a question
        except KeyboardInterrupt:
            self.console.print("[grey62]  stopped.[/]\n")
        except Exception as exc:  # noqa: BLE001 - keep the console alive, show what went wrong
            self.error(f"{type(exc).__name__}: {exc}")
        return True

    def error(self, message: str) -> None:
        self.console.print(Panel(escape(message), title="oops", title_align="left", border_style="red", expand=False))

    # ----------------------------------------------------------- commands

    def cmd_ask(self, question: str) -> None:
        if not question:
            raise ValueError("ask what? e.g. ask what is the latest stable Python version")
        view = AskView({name: tool.icon for name, tool in self.agent.tools.items()})
        events = Events(
            on_text=view.on_text,
            on_tool_start=view.on_tool_start,
            on_tool_end=view.on_tool_end,
            on_thinking=view.on_thinking,
        )
        with Live(get_renderable=view.render, console=self.console, refresh_per_second=12, transient=True):
            answer = self.agent.ask(question, events)
        self.show_answer(view, answer)
        self.history.append({"time": datetime.now().strftime("%H:%M:%S"), "question": question, "answer": answer})

    def show_answer(self, view: AskView, answer: Answer) -> None:
        for step in view.steps:
            self.console.print(step)
        stats = (
            f"{glyph('🔧')} {len(answer.tool_runs)} tool call{'s' if len(answer.tool_runs) != 1 else ''} · "
            f"{answer.completion_tokens} tokens · {glyph('⚡')} {answer.tokens_per_s:.1f} tok/s · "
            f"{glyph('⌛')} {answer.seconds:.1f} s"
        )
        self.console.print(
            Panel(
                Markdown(answer.text),
                title=f"{glyph('🤖')} {APP_NAME}",
                title_align="left",
                subtitle=stats,
                subtitle_align="right",
                border_style="#00afff",
                box=box.ROUNDED,
                padding=(1, 2),
            )
        )
        if answer.sources:
            table = Table(
                box=box.SIMPLE,
                show_header=False,
                padding=(0, 1),
                title=f"{glyph('📚')} " + ("Sources" if answer.cited else "Pages the answer is based on"),
                title_justify="left",
                title_style="bold",
            )
            table.add_column(style="bold cyan", justify="right")
            table.add_column()
            for s in answer.sources:
                table.add_row(
                    f"[{s.n}]", Text.assemble((short(s.title, 70), "white"), ("\n" + s.url, "grey62 underline"))
                )
            self.console.print(table)
        self.console.print()

    def cmd_new(self, _: str) -> None:
        self.agent.new_conversation()
        self.console.print("[green3]  New conversation.[/] Previous questions and sources are forgotten.\n")

    def cmd_search(self, query: str) -> None:
        if not query:
            raise ValueError("search what? e.g. search rtx 3060 laptop tdp")
        with self.console.status(f"[cyan]Searching the web for {escape(query)}…"):
            result, run = self.agent.run_tool("web_search", {"query": query, "max_results": 8})
        if not run.ok:
            raise RuntimeError(result)
        table = Table(title=f"Web results: {query}", box=box.ROUNDED, header_style="bold cyan", title_style="bold")
        table.add_column("#", style="bold cyan", justify="right")
        table.add_column("Result")
        for block in result.split("\n[")[1:]:
            n, _, body = block.partition("] ")
            lines = [ln.strip() for ln in body.splitlines()]
            title, url, snippet = (lines + ["", "", ""])[:3]
            table.add_row(
                f"[{n}]",
                Text.assemble((title + "\n", "bold"), (url + "\n", "grey62 underline"), (short(snippet, 200), "")),
            )
        self.console.print(table)
        self.console.print(
            f"  [grey62]{run.seconds:.1f} s · added to [bold]sources[/]; the model can use them too.[/]\n"
        )

    def cmd_read(self, url: str) -> None:
        if not url:
            raise ValueError("read which page? e.g. read https://kubernetes.io/releases/")
        with self.console.status(f"[cyan]Reading {escape(url)}…"):
            result, run = self.agent.run_tool("fetch_page", {"url": url})
        if not run.ok:
            raise RuntimeError(result)
        header, _, text = result.removesuffix(CITE_HINT).partition("\n\n")
        self.console.print(
            Panel(
                short(text, 1500),
                title=escape(header.splitlines()[0]),
                title_align="left",
                subtitle=f"{len(text):,} characters · {run.seconds:.1f} s",
                border_style="cyan",
                padding=(1, 2),
            )
        )

    def cmd_sources(self, _: str) -> None:
        items = self.agent.ctx.sources.items
        if not items:
            self.console.print("  No sources yet. Ask something that needs the web.\n")
            return
        table = Table(
            title="Sources in this conversation", box=box.ROUNDED, header_style="bold cyan", title_style="bold"
        )
        table.add_column("#", style="bold cyan", justify="right")
        table.add_column("Title")
        table.add_column("URL", style="grey62")
        for s in items:
            table.add_row(f"[{s.n}]", short(s.title, 60), s.url)
        self.console.print(table)

    def cmd_tools(self, _: str) -> None:
        table = Table(title="Tools the model can call", box=box.ROUNDED, header_style="bold cyan", title_style="bold")
        table.add_column("")
        table.add_column("Tool", style="bold cyan")
        table.add_column("What it does")
        for tool in self.agent.tools.values():
            table.add_row(glyph(tool.icon), tool.name, tool.description)
        self.console.print(table)
        self.console.print("  All web access is read-only; local and private network addresses are blocked.\n")

    def cmd_model(self, _: str) -> None:
        table = Table(box=box.ROUNDED, show_header=False, title="AI model", title_style="bold")
        table.add_column(style="bold cyan")
        table.add_column()
        table.add_row("Model", getattr(self.llm, "name", "?"))
        params = getattr(self.llm, "parameters", 0)
        if params:
            table.add_row("Parameters", f"{params / 1e9:.1f} billion")
        table.add_row("Weights", getattr(self.llm, "quantization", "?"))
        table.add_row("Context", f"{getattr(self.llm, 'context', 0):,} tokens per conversation")
        table.add_row("Max answer", f"{getattr(self.llm, 'max_new_tokens', 0):,} tokens")
        if hasattr(self.llm, "load_seconds"):
            table.add_row("Loaded in", f"{self.llm.load_seconds:.1f} s")
        table.add_row("Runs", "inside this process (PyTorch + transformers), no server")
        self.console.print(table)

    def cmd_gpu(self, _: str) -> None:
        table = Table(box=box.ROUNDED, show_header=False, title="GPU status", title_style="bold")
        table.add_column(style="bold cyan")
        table.add_column()
        table.add_row("Device", getattr(self.llm, "device_name", "?"))
        table.add_row("Process", f"{Path(sys.executable).name} (PID {os.getpid()})")
        table.add_row("Engine", getattr(self.llm, "quantization", "?"))
        if sys.platform == "darwin":
            with self.console.status("[cyan]Reading memory counters…"):
                info = mac_memory_info(os.getpid())
            for label, value in info.items():
                table.add_row(label, value)
            self.console.print(table)
            self.console.print(
                "  Activity Monitor shows this process as "
                f"[bold]{Path(sys.executable).name}[/]; its GPU tab (Window ▸ GPU History) shows the load.\n"
            )
            return
        if getattr(self.llm, "device_name", "CPU") not in ("CPU", "Fake GPU"):
            allocated, reserved = self.llm.memory_mib() if hasattr(self.llm, "memory_mib") else (0.0, 0.0)
            if reserved:
                table.add_row("PyTorch memory", f"{allocated:,.0f} MiB in use, {reserved:,.0f} MiB reserved")
            with self.console.status("[cyan]Reading GPU counters…"):
                smi = nvidia_smi()
                own = windows_process_gpu_mib(os.getpid())
            if own is not None:
                table.add_row("This process (Windows)", f"[bold green3]{own:,.0f} MiB[/] dedicated GPU memory")
            if smi:
                table.add_row("GPU memory (all apps)", f"{smi['memory.used']} / {smi['memory.total']} MiB")
                table.add_row("Utilisation", f"{smi['utilization.gpu']} %")
                table.add_row("Temperature", f"{smi['temperature.gpu']} °C")
                table.add_row("Power", f"{smi['power.draw']} W")
        self.console.print(table)
        self.console.print(
            "  In another window: [bold cyan]nvidia-smi[/] shows this process as "
            f"[bold]{Path(sys.executable).name}[/].\n"
        )

    def cmd_bench(self, _: str) -> None:
        messages = [{"role": "user", "content": "Explain in about 150 words how a GPU speeds up neural networks."}]
        saved = (getattr(self.llm, "temperature", None), getattr(self.llm, "max_new_tokens", None))
        if saved[0] is not None:
            self.llm.temperature, self.llm.max_new_tokens = 0.0, 200
        try:
            with self.console.status(f"[cyan]Generating on {getattr(self.llm, 'device_name', 'the GPU')}…"):
                reply = self.llm.chat(messages)
        finally:
            if saved[0] is not None:
                self.llm.temperature, self.llm.max_new_tokens = saved
        self.console.print(
            Panel(
                Text.assemble(
                    ("Prompt       ", "grey62"),
                    (f"{reply.prompt_tokens} tokens\n", ""),
                    ("Generated    ", "grey62"),
                    (f"{reply.completion_tokens} tokens in {reply.seconds:.1f} s\n", ""),
                    ("Speed        ", "grey62"),
                    (f"{reply.tokens_per_s:.1f} tokens / second", "bold bright_green"),
                ),
                title="bench",
                title_align="left",
                border_style="magenta",
                expand=False,
                padding=(1, 2),
            )
        )

    def cmd_history(self, _: str) -> None:
        if not self.history:
            self.console.print("  Nothing yet. Just type a question.\n")
            return
        table = Table(title="This session", box=box.ROUNDED, header_style="bold cyan", title_style="bold")
        for col in ("Time", "Question", "Tools", "Sources", "Tok/s", "Time taken"):
            table.add_column(col, justify="right" if col in ("Tools", "Sources", "Tok/s", "Time taken") else "left")
        for h in self.history:
            a: Answer = h["answer"]
            table.add_row(
                h["time"],
                short(h["question"], 50),
                str(len(a.tool_runs)),
                str(len(a.sources)),
                f"{a.tokens_per_s:.1f}",
                f"{a.seconds:.1f} s",
            )
        self.console.print(table)

    def cmd_clear(self, _: str) -> None:
        self.console.clear()

    def cmd_help(self, _: str) -> None:
        table = Table(title="Commands", box=box.ROUNDED, header_style="bold cyan", title_style="bold")
        table.add_column("Command", style="bold cyan", no_wrap=True)
        table.add_column("What it does")
        table.add_column("Example", style="green3")
        for name, (what, example) in COMMANDS.items():
            table.add_row(name, what, example)
        self.console.print(table)
        self.console.print(
            "  Just type a question, e.g. [green3]what is the latest stable Python version?[/]  "
            "The model decides when to search the web.\n"
            "  Keys: [bold]Tab[/] completes commands · [bold]↑/↓[/] history · [bold]Ctrl+C[/] stops an answer · "
            "[bold cyan]help[/] shows this list again · [bold cyan]bye[/] exits\n"
        )

    # ----------------------------------------------------------- banner

    def banner(self) -> None:
        tools = ", ".join(self.agent.tools)
        load = f" · loaded in {self.llm.load_seconds:.0f} s" if hasattr(self.llm, "load_seconds") else ""
        info = Text.assemble(
            (f"{glyph('✦')} {APP_NAME} ", "bold white"),
            (f"v{__version__}", "grey62"),
            ("  a local AI model that can search and read the web\n", "grey62"),
            ("Model    ", "bold cyan"),
            (f"{getattr(self.llm, 'display_name', '?')} · {getattr(self.llm, 'quantization', '')}{load}\n", "white"),
            ("GPU      ", "bold cyan"),
            (f"{getattr(self.llm, 'device_name', '?')}\n", "white"),
            ("Process  ", "bold cyan"),
            (f"{Path(sys.executable).name} · PID {os.getpid()}\n", "white"),
            ("Tools    ", "bold cyan"),
            (tools, "white"),
        )
        self.console.print(
            Panel(Group(logo(), Text(""), info), border_style="#00afff", box=box.ROUNDED, padding=(1, 3), expand=False)
        )


# ------------------------------------------------------------------ input loop


PROMPT_WORD = "webfinderai"
PROMPT_GRADIENT = [
    "#00f0c8",
    "#00e1e1",
    "#00c8f5",
    "#00afff",
    "#2896ff",
    "#5f87ff",
    "#8778ff",
    "#a064ff",
    "#c35aff",
    "#d75fff",
    "#ff5fd7",
]
PROMPT_PARTS = [  # (text, colour): "🌐 webfinderai ❯" with a cyan-to-pink gradient
    ("🌐", "#00d7ff"),
    (" ", ""),
    *zip(PROMPT_WORD, PROMPT_GRADIENT, strict=True),
    (" ", ""),
    ("❯", "#ff5fd7"),
    (" ", ""),
]


def prompt_symbol(text: str) -> str:
    """Symbols the classic console cannot draw get a fallback: ❯ is missing from its fonts."""
    if text == "❯":
        return "»" if is_classic_console() else "❯"
    return glyph(text) if text == "🌐" else text


def prompt_text() -> str:
    """The prompt as plain text."""
    return "".join(prompt_symbol(t) for t, _ in PROMPT_PARTS)


def prompt_markup() -> str:
    """The prompt with rich colours (used when input is piped or prompt_toolkit is missing)."""
    return "".join(f"[bold {colour}]{prompt_symbol(text)}[/]" if colour else text for text, colour in PROMPT_PARTS)


def prompt_html() -> str:
    """The prompt for prompt_toolkit."""
    return "".join(
        f"<style fg='{colour}'><b>{prompt_symbol(text)}</b></style>" if colour else text
        for text, colour in PROMPT_PARTS
    )


def read_lines(app: App):
    """Yield command lines: a rich prompt with completion when interactive, plain lines otherwise."""
    if not sys.stdin.isatty():
        for line in sys.stdin:
            app.console.print(f"{prompt_markup()}{escape(line.rstrip())}")
            yield line
        return
    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
        from prompt_toolkit.completion import WordCompleter
        from prompt_toolkit.cursor_shapes import CursorShape
        from prompt_toolkit.formatted_text import HTML
        from prompt_toolkit.history import FileHistory, InMemoryHistory
    except ImportError:
        while True:
            try:
                yield app.console.input(prompt_markup())
            except (EOFError, KeyboardInterrupt):
                return

    history_file = Path(__file__).resolve().parent.parent / ".webfinderai_history"
    try:
        history = FileHistory(str(history_file))
    except OSError:
        history = InMemoryHistory()
    toolbar = HTML(
        f" <b>{escape(getattr(app.llm, 'device_name', ''))}</b> · {Path(sys.executable).name} PID {os.getpid()} · "
        "<b>Tab</b> complete · <b>↑</b> history · <b>Ctrl+C</b> stop · <b>help</b> · <b>bye</b> "
    )
    session = PromptSession(
        history=history,
        completer=WordCompleter(list(COMMANDS), ignore_case=True, sentence=True),
        auto_suggest=AutoSuggestFromHistory(),
        bottom_toolbar=toolbar,
        cursor=CursorShape.BLOCK,  # a solid block cursor instead of the thin line
    )
    prompt = HTML(prompt_html())
    while True:
        try:
            yield session.prompt(prompt)
        except KeyboardInterrupt:
            continue
        except EOFError:
            return


def build_agent(args: argparse.Namespace, console: Console) -> Agent:
    from webfinder.llm import load_llm

    with console.status(f"[cyan]Loading the AI model onto the {'CPU' if args.device == 'cpu' else 'GPU'}…"):
        llm = load_llm(args.model_dir, device=args.device, max_new_tokens=args.max_new_tokens, context=args.context)
    transport = None
    if args.ipv4:
        import httpx

        transport = httpx.HTTPTransport(local_address="0.0.0.0", retries=1)  # noqa: S104 - outgoing IPv4 only
    ctx = ToolContext(client=make_client(transport), sources=Sources())
    return Agent(llm, default_tools(), ctx, max_steps=args.max_steps)


def main(argv: list[str] | None = None) -> int:
    from webfinder.llm import DEFAULT_MODEL_DIR, smart_model_dir

    parser = argparse.ArgumentParser(
        prog="webfinderai", description=f"{APP_NAME}: a local AI model that can use the web"
    )
    parser.add_argument("--ask", metavar="QUESTION", help="answer one question and exit")
    parser.add_argument(
        "--smart",
        action="store_true",
        help="use Qwen3-4B, which reads pages more carefully (Windows: transformers, ~8-14 tok/s; "
        "Mac: llama.cpp + Metal)",
    )
    parser.add_argument("--model-dir", default=os.environ.get("WEBFINDERAI_MODEL_DIR"), help="a model folder to use")
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "metal", "cpu"],
        help="auto (default): Metal on Apple Silicon Macs, CUDA on NVIDIA GPUs, else CPU",
    )
    parser.add_argument("--max-steps", type=int, default=6, help="model calls per question (default 6)")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--context", type=int, default=12_288, help="token limit per conversation")
    parser.add_argument(
        "--ipv4",
        action="store_true",
        default=bool(os.environ.get("WEBFINDERAI_IPV4")),
        help="connect to websites over IPv4 only (if your IPv6 is flaky)",
    )
    args = parser.parse_args(argv)

    enable_windows_vt()
    # keep library chatter out of the console: the search library's HTTP client (Rust) logs
    # connection resets it recovers from, and urllib3 warns about an optional SOCKS package
    os.environ.setdefault("RUST_LOG", "off")
    warnings.filterwarnings("ignore", message=".*SOCKS support.*")
    console = Console(highlight=False)
    started = time.perf_counter()
    try:
        if not args.model_dir:
            args.model_dir = str(smart_model_dir() if args.smart else DEFAULT_MODEL_DIR)
        agent = build_agent(args, console)
    except (RuntimeError, OSError, FileNotFoundError) as exc:
        console.print(f"[bold red]error:[/] {escape(str(exc))}")
        return 1
    app = App(agent, console)
    if args.ask:
        app.handle(args.ask)
        return 0
    app.banner()
    app.cmd_help("")  # show every command right away
    console.print(f"  [grey50]ready in {time.perf_counter() - started:.0f} s[/]\n")
    set_block_cursor(console, True)
    try:
        for line in read_lines(app):
            if not app.handle(line):
                break
    finally:
        set_block_cursor(console, False)
    console.print(f"[grey62]Unloading the model from the GPU. Bye! {glyph('👋')}[/]")
    return 0


def set_block_cursor(console: Console, on: bool) -> None:
    """Steady block cursor while the app runs (DECSCUSR 2); back to the terminal's default after."""
    if console.is_terminal:
        console.file.write("\x1b[2 q" if on else "\x1b[0 q")
        console.file.flush()
