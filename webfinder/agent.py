"""The agent loop: ask the model, run the tools it calls, feed the results back, repeat.

    question -> model -> tool calls? -> run tools -> results -> model -> ... -> answer [1][2]

At most `max_steps` model calls per question; the last one is made without tools so the model
has to answer with what it found.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from webfinder.llm import LLM, Reply
from webfinder.net import BlockedURL
from webfinder.tools import Source, Tool, ToolContext

SYSTEM_PROMPT = """You are WebFinderAI, an assistant whose AI model runs locally on the user's GPU. \
You can read the internet through tools: searches go to public search engines and pages are \
downloaded from their websites; nothing else leaves the computer. Today is {today}.

How to work:
- For anything recent, factual, numeric or that you are not sure about, use web_search first, \
then fetch_page on the 1-2 most relevant results to read the details. Use wikipedia for \
background on well-known topics, calculator for arithmetic and current_time for the date or time.
- Every fact from a tool result must be followed by its source number in square brackets, \
for example: "Spain won the final 1-0 [2]." Never write "here", "this link" or "according to the \
search results" instead of a number. Only cite sources you actually received from a tool, and \
never invent URLs, numbers or quotes. Do not list sources or URLs at the end: the app shows them.
- If search snippets are not enough to be sure, read the best page with fetch_page before answering.
- When page text and a search snippet disagree, trust the page text: snippets can be out of date.
- Report only what has already happened. Words like "upcoming", "planned", "will", "beta" or \
"release candidate" describe things that are not released yet.
- If the tools fail or find nothing useful, say so plainly.
- Answer without tools only for greetings, small talk, and rewriting or explaining text the user gave you.
- If asked who you are, answer in your own words along these lines: "I'm WebFinderAI, the open \
{model} model running on your own GPU. I can search the web, read pages and Wikipedia, do \
calculations and tell the time, and I show my sources."
- Be concise and clear. Use short paragraphs or bullet points. Answer in the user's language."""

KEEP_TOOL_CHARS = 1500  # older tool results are shortened to this to save context

RESEARCH_NUDGE = (
    "Before answering, check the facts with your tools: use web_search (and fetch_page if needed), "
    "or calculator for arithmetic. Then answer with citations like [1]."
)
SMALL_TALK = re.compile(
    r"^\s*(hi|hello|hey|hii+|namaste|thanks|thank you|thx|ok|okay|bye|good (morning|afternoon|evening|night)"
    r"|who are you|what are you|what can you do|how are you)\b",
    re.I,
)
CITATION_VARIANT = re.compile(r"\[(?:n|source|ref)\s*(\d{1,3})\]", re.I)  # [n2], [source 2] -> [2]
URL_LINE = re.compile(r"^\s*(\[\d{1,3}\]|[-*•]|\d+\.)?\s*<?https?://\S+>?\s*$")
SOURCES_HEADING = re.compile(r"^\s*(\*\*)?(sources?|references?)(\*\*)?\s*:?.*$", re.I)


def _move_leading_citation(text: str) -> str:
    """'[2] Spain won.' -> 'Spain won [2].' and '[9] It is 1.37 [9].' -> 'It is 1.37 [9].'"""
    match = re.match(r"^((?:\[\d{1,3}\])+)\s*(\S.*)$", text, re.S)
    if not match:
        return text
    cites, rest = match.groups()
    if all(c in rest for c in re.findall(r"\[\d{1,3}\]", cites)):
        return rest
    moved = re.sub(r"([.!?])(\s|$)", lambda m: f" {cites}{m.group(1)}{m.group(2)}", rest, count=1)
    return moved if moved != rest else f"{rest} {cites}"


def clean_answer(text: str) -> str:
    """Tidy the model's citations ('[n2]' -> '[2]') and drop a trailing list of URLs or a
    'Sources:' section, because the app shows the cited sources itself."""
    text = CITATION_VARIANT.sub(lambda m: f"[{m.group(1)}]", text)
    text = _move_leading_citation(text.strip())
    lines = text.rstrip().splitlines()
    while lines and (URL_LINE.match(lines[-1]) or SOURCES_HEADING.match(lines[-1]) or not lines[-1].strip()):
        lines.pop()
    return "\n".join(lines).strip() or text.strip()


def needs_research(question: str) -> bool:
    """Factual questions should be checked on the web; greetings and short chat need not."""
    return not SMALL_TALK.match(question) and len(question.split()) >= 3


@dataclass
class ToolRun:
    name: str
    arguments: dict
    ok: bool
    seconds: float
    summary: str  # short description for the screen


@dataclass
class Answer:
    text: str
    sources: list[Source]  # cited in the answer, or else the pages the tools returned for it
    tool_runs: list[ToolRun] = field(default_factory=list)
    cited: bool = True  # False when the model gave no [n] and `sources` are the pages it was given
    model_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    generation_seconds: float = 0.0
    seconds: float = 0.0

    @property
    def tokens_per_s(self) -> float:
        return self.completion_tokens / self.generation_seconds if self.generation_seconds else 0.0


@dataclass
class Events:
    """Callbacks for the UI; all optional."""

    on_text: Callable[[str], None] | None = None  # streamed answer text
    on_tool_start: Callable[[str, dict], None] | None = None
    on_tool_end: Callable[[ToolRun], None] | None = None
    on_thinking: Callable[[int], None] | None = None  # model call number, starting at 1


def summarize_result(name: str, result: str) -> str:
    if name == "web_search":
        listing, _, page = result.partition("\n\nText of result ")
        count = listing.count("\n[")
        read = f" · read [{page.split(']', 1)[0].lstrip('[')}]" if page else ""
        return f"{count} results{read}" if count else result[:60]
    if name in ("fetch_page", "wikipedia"):
        lines = result.splitlines()
        return lines[0][:70] if lines else "read"
    return result.replace("\n", " ")[:70]


class Agent:
    def __init__(self, llm: LLM, tools: dict[str, Tool], ctx: ToolContext, max_steps: int = 6) -> None:
        self.llm = llm
        self.tools = tools
        self.ctx = ctx
        self.max_steps = max_steps
        self.messages: list[dict] = []
        self.new_conversation()

    def new_conversation(self) -> None:
        today = self.ctx.now().strftime("%A, %d %B %Y")
        model = getattr(self.llm, "display_name", "") or "small open"
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT.format(today=today, model=model)}]
        self.ctx.sources.clear()

    @property
    def schemas(self) -> list[dict]:
        return [t.schema() for t in self.tools.values()]

    def run_tool(self, name: str, arguments: dict) -> tuple[str, ToolRun]:
        started = time.perf_counter()
        tool = self.tools.get(name)
        try:
            if tool is None:
                raise ValueError(f"unknown tool {name!r}; available: {', '.join(self.tools)}")
            result = tool.run(arguments, self.ctx)
            ok = True
        except BlockedURL as exc:
            result, ok = f"Blocked: {exc}", False
        except Exception as exc:  # noqa: BLE001 - the model sees the error and can try something else
            result, ok = f"Error: {type(exc).__name__}: {exc}", False
        run = ToolRun(name, arguments, ok, time.perf_counter() - started, summarize_result(name, result))
        return result, run

    def _shrink_old_tool_results(self) -> None:
        for message in self.messages:
            if message["role"] == "tool" and len(message["content"]) > KEEP_TOOL_CHARS:
                message["content"] = message["content"][:KEEP_TOOL_CHARS] + "\n[... shortened ...]"

    def ask(self, question: str, events: Events | None = None) -> Answer:
        """Answer *question*. If interrupted (Ctrl+C) the conversation is left as it was."""
        checkpoint = len(self.messages)
        try:
            return self._ask(question, events or Events())
        except BaseException:
            del self.messages[checkpoint:]
            raise

    def _ask(self, question: str, events: Events) -> Answer:
        started = time.perf_counter()
        self._shrink_old_tool_results()
        self.messages.append({"role": "user", "content": question})
        answer = Answer("", [])
        known_sources = len(self.ctx.sources.items)
        research_nudge: dict | None = None  # sent once if the model answers a factual question from memory
        try:
            for step in range(1, self.max_steps + 1):
                last = step == self.max_steps
                if events.on_thinking:
                    events.on_thinking(step)
                final_nudge = {"role": "system", "content": "Answer now using what you found; do not call more tools."}
                if last:
                    self.messages.append(final_nudge)
                try:
                    reply: Reply = self.llm.chat(self.messages, None if last else self.schemas, events.on_text)
                finally:
                    if last:
                        self.messages.remove(final_nudge)
                answer.model_calls += 1
                answer.prompt_tokens += reply.prompt_tokens
                answer.completion_tokens += reply.completion_tokens
                answer.generation_seconds += reply.seconds
                if reply.tool_calls and not last:
                    self._run_tool_calls(reply, answer, events)
                    continue
                if not answer.tool_runs and research_nudge is None and not last and needs_research(question):
                    # Small models often answer facts from memory, and get them wrong: send it back once.
                    research_nudge = {"role": "system", "content": RESEARCH_NUDGE}
                    self.messages.append(research_nudge)
                    continue
                answer.text = clean_answer(reply.text) or "I could not put together an answer. Try rephrasing."
                break
        finally:
            if research_nudge is not None and research_nudge in self.messages:
                self.messages.remove(research_nudge)
        self.messages.append({"role": "assistant", "content": answer.text})
        answer.sources = self.ctx.sources.cited(answer.text)
        if not answer.sources:  # the model forgot to cite: still show which pages it was given
            answer.sources = self.ctx.sources.items[known_sources:]
            answer.cited = False
        answer.seconds = time.perf_counter() - started
        return answer

    def _run_tool_calls(self, reply: Reply, answer: Answer, events: Events) -> None:
        self.messages.append(
            {
                "role": "assistant",
                "content": reply.text,
                "tool_calls": [
                    {"type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                    for c in reply.tool_calls
                ],
            }
        )
        for call in reply.tool_calls:
            if events.on_tool_start:
                events.on_tool_start(call.name, call.arguments)
            result, run = self.run_tool(call.name, call.arguments)
            answer.tool_runs.append(run)
            if events.on_tool_end:
                events.on_tool_end(run)
            self.messages.append({"role": "tool", "name": call.name, "content": result})

    def transcript(self) -> str:
        """The conversation as JSON (for debugging)."""
        return json.dumps(self.messages, indent=2, ensure_ascii=False)
