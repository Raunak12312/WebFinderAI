"""Tools the model can call: web search, reading pages, Wikipedia, a calculator and the clock.

Every tool takes JSON arguments chosen by the model and returns plain text for the model to read.
Web results are numbered ([1], [2]…) in a shared source list so the answer can cite them.
"""

from __future__ import annotations

import ast
import json
import math
import operator
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from html import unescape
from urllib.parse import quote

import httpx

from webfinder import net

MAX_PAGE_CHARS = 6000  # what the model gets from one page (~1,500 tokens)
TOP_PAGE_CHARS = 3000  # text of the top search result added to every search (~750 tokens)
# Repeated at the end of every web result: small models follow an instruction best when it is the
# last thing they read. Measured on 6 questions: 3/6 answers cited without it, 6/6 with it.
CITE_HINT = (
    "\n\n(Use what these results say to answer. After each fact you use, add the number of the "
    "result it came from in square brackets.)"
)


# ------------------------------------------------------------------ sources


@dataclass
class Source:
    n: int
    title: str
    url: str


@dataclass
class Sources:
    """Numbered list of every web page the tools returned in this conversation."""

    items: list[Source] = field(default_factory=list)

    def add(self, title: str, url: str) -> int:
        for s in self.items:
            if s.url == url:
                if title and (not s.title or s.title == s.url):
                    s.title = title
                return s.n
        n = len(self.items) + 1
        self.items.append(Source(n, (title or url).strip(), url))
        return n

    def cited(self, text: str) -> list[Source]:
        """Sources whose [n] appears in *text*, in order of first citation."""
        seen: list[int] = []
        for match in re.finditer(r"\[(\d{1,3})\]", text):
            n = int(match.group(1))
            if n not in seen and 1 <= n <= len(self.items):
                seen.append(n)
        return [self.items[n - 1] for n in seen]

    def clear(self) -> None:
        self.items.clear()


# ------------------------------------------------------------------ tool plumbing

SearchFn = Callable[[str, int], list[dict]]  # (query, max_results) -> [{"title", "href", "body"}]


def ddg_search(query: str, max_results: int) -> list[dict]:
    """Web search through the `ddgs` metasearch library (no API key needed).

    All engines are asked at the same time and the first one to return real results wins, so a
    slow or blocked engine does not hold up the answer. (Some engines block automated searches
    from some networks; some return internal redirect links instead of URLs; both are skipped.)
    Choose engines with WEBFINDERAI_SEARCH_ENGINES, e.g. "bing,google".
    """
    import os
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

    from ddgs import DDGS

    engines = [e.strip() for e in os.environ.get("WEBFINDERAI_SEARCH_ENGINES", SEARCH_ENGINES).split(",") if e.strip()]

    def ask(engine: str) -> list[dict]:
        try:
            results = DDGS().text(query, max_results=max_results, backend=engine) or []
        except Exception:  # noqa: BLE001 - "no results", rate limits, network: another engine may answer
            return []
        results = [r for r in results if str(r.get("href", "")).startswith(("http://", "https://"))]
        return [{**r, "engine": engine} for r in results]

    pool = ThreadPoolExecutor(max_workers=len(engines) or 1, thread_name_prefix="search")
    pending = {pool.submit(ask, engine) for engine in engines}
    try:
        while pending:
            done, pending = wait(pending, timeout=SEARCH_TIMEOUT, return_when=FIRST_COMPLETED)
            if not done:
                break  # every engine is too slow
            for future in done:
                if future.result():
                    return future.result()
        return []
    finally:
        pool.shutdown(wait=False, cancel_futures=True)  # slower engines finish in the background


SEARCH_ENGINES = "google,bing,yahoo,duckduckgo"
SEARCH_TIMEOUT = 15  # seconds to wait for the next engine to answer


@dataclass
class ToolContext:
    client: httpx.Client
    sources: Sources
    search: SearchFn = ddg_search
    resolver: net.Resolver = net.system_resolver
    now: Callable[[], datetime] = lambda: datetime.now().astimezone()
    read_top_result: bool = True  # web_search also reads the first result's page


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    run: Callable[[dict, ToolContext], str]
    icon: str = "⚙"

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": self.parameters},
        }


def _str_arg(args: dict, name: str) -> str:
    value = args.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"'{name}' must be a non-empty string")
    return value.strip()


# ------------------------------------------------------------------ the tools


def clean_title(title: str) -> str:
    """Some engines glue several titles together ("X - Wikipedia2026 Y - WikipediaT…"):
    keep the first one."""
    title = re.sub(r"\s+", " ", unescape(title or "")).strip()
    match = re.match(r"^(.+? - [A-Z][\w.]+?)(?=[A-Z0-9][a-z0-9])", title)
    if match and len(match.group(1)) >= 10:
        return match.group(1).strip()
    return title


def web_search(args: dict, ctx: ToolContext) -> str:
    query = _str_arg(args, "query")
    max_results = max(1, min(int(args.get("max_results") or 5), 8))
    results = ctx.search(query, max_results)
    if not results:
        return f"No results for {query!r}."
    lines, seen = [], set()
    for r in results:
        url = r.get("href") or r.get("url") or ""
        if not url or url in seen:
            continue
        seen.add(url)
        title = clean_title(r.get("title", ""))
        n = ctx.sources.add(title, url)
        lines.append(f"[{n}] {title}\n    {url}\n    {(r.get('body') or '').strip()[:300]}")
    top = read_top_result(lines, ctx) if ctx.read_top_result else ""
    return "Search results:\n" + "\n".join(lines) + top + CITE_HINT


def read_top_result(lines: list[str], ctx: ToolContext) -> str:
    """Also read the first result's page. Snippets are often stale or cut off, and small models
    rarely open pages themselves (e.g. they reported an older Kubernetes version from a snippet
    while the official page listed the newer one)."""
    for line in lines[:2]:  # the first result, or the second if the first cannot be read
        n, url = line.split("]", 1)[0].lstrip("["), line.splitlines()[1].strip()
        try:
            page = net.fetch(url, ctx.client, ctx.resolver)
        except Exception:  # noqa: BLE001, S112 - blocked, timeout, network: try the next result
            continue
        if page.status >= 400 or "html" not in page.content_type:
            continue
        text, _ = _html_to_text(page.text, page.url)
        if len(text) > 80:  # skip near-empty pages (cookie walls, JavaScript-only sites)
            return f"\n\nText of result [{n}] (first {TOP_PAGE_CHARS:,} characters):\n{text[:TOP_PAGE_CHARS]}"
    return ""


def _html_to_text(html: str, url: str) -> tuple[str, str]:
    """Readable main text and title of an HTML page."""
    title_match = re.search(r"<title[^>]*>(.*?)</title>", html, re.I | re.S)
    title = unescape(re.sub(r"\s+", " ", title_match.group(1))).strip() if title_match else ""
    text = ""
    try:
        import trafilatura

        text = trafilatura.extract(html, url=url, include_comments=False, include_tables=True) or ""
    except Exception:  # noqa: BLE001 - fall back to crude tag stripping below
        text = ""
    if not text:
        stripped = re.sub(r"(?is)<(script|style|noscript|svg|head)[^>]*>.*?</\1>", " ", html)
        stripped = re.sub(r"(?s)<[^>]+>", " ", stripped)
        text = re.sub(r"\s+", " ", unescape(stripped)).strip()
    return text, title


def fetch_page(args: dict, ctx: ToolContext) -> str:
    url = _str_arg(args, "url")
    page = net.fetch(url, ctx.client, ctx.resolver)
    if page.status >= 400:
        return f"Could not read {page.url}: HTTP {page.status}."
    if "html" in page.content_type or page.text.lstrip()[:15].lower().startswith(("<!doctype", "<html")):
        text, title = _html_to_text(page.text, page.url)
    elif page.content_type.startswith(("text/", "application/json", "application/xml")) or not page.content_type:
        text, title = page.text, ""
    else:
        return f"{page.url} is {page.content_type}, which I cannot read as text."
    n = ctx.sources.add(title, page.url)
    cut = len(text) > MAX_PAGE_CHARS
    text = text[:MAX_PAGE_CHARS]
    note = " (page shortened)" if cut or page.truncated else ""
    return f"[{n}] {title or page.url}\n{page.url}{note}\n\n{text}{CITE_HINT}"


def wikipedia(args: dict, ctx: ToolContext) -> str:
    query = _str_arg(args, "query")
    lang = str(args.get("lang") or "en").lower()
    if not re.fullmatch(r"[a-z]{2,3}", lang):
        raise ValueError("lang must be a Wikipedia language code like 'en' or 'hi'")
    base = f"https://{lang}.wikipedia.org"
    search = net.fetch(f"{base}/w/rest.php/v1/search/page?q={quote(query)}&limit=1", ctx.client, ctx.resolver)
    pages = json.loads(search.text).get("pages") or []
    if not pages:
        return f"No Wikipedia article found for {query!r}."
    key = pages[0]["key"]
    summary = net.fetch(f"{base}/api/rest_v1/page/summary/{quote(key, safe='')}", ctx.client, ctx.resolver)
    data = json.loads(summary.text)
    url = (data.get("content_urls") or {}).get("desktop", {}).get("page") or f"{base}/wiki/{quote(key)}"
    n = ctx.sources.add(f"{data.get('title', key)} - Wikipedia", url)
    return f"[{n}] {data.get('title', key)} (Wikipedia)\n{url}\n\n{data.get('extract', '').strip()}{CITE_HINT}"


_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_FUNCS = {
    name: getattr(math, name)
    for name in ("sqrt", "log", "log10", "log2", "exp", "sin", "cos", "tan", "floor", "ceil", "factorial")
} | {"abs": abs, "round": round, "min": min, "max": max}
_CONSTS = {"pi": math.pi, "e": math.e}


def safe_eval(expression: str) -> float:
    """Evaluate arithmetic without eval(): numbers, + - * / // % **, a few math functions."""

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.Name) and node.id in _CONSTS:
            return _CONSTS[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("exponent too large")
            return _OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
            if node.keywords:
                raise ValueError("keyword arguments are not supported")
            return _FUNCS[node.func.id](*(ev(a) for a in node.args))
        raise ValueError(f"unsupported expression: {ast.dump(node)[:60]}")

    if len(expression) > 200:
        raise ValueError("expression too long")
    return ev(ast.parse(expression.replace("^", "**").replace("×", "*"), mode="eval"))


def calculator(args: dict, ctx: ToolContext) -> str:
    expression = _str_arg(args, "expression")
    result = safe_eval(expression)
    if isinstance(result, float) and result.is_integer() and abs(result) < 1e15:
        result = int(result)
    return f"{expression} = {result}"


def current_time(args: dict, ctx: ToolContext) -> str:
    now = ctx.now()
    return f"Now: {now.strftime('%A, %d %B %Y, %H:%M')} ({now.tzname() or 'local time'})"


def default_tools() -> dict[str, Tool]:
    tools = [
        Tool(
            "web_search",
            "Search the web. Use it for anything recent, factual or that you are unsure about. "
            "Returns numbered results with title, URL and snippet.",
            {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "search query"},
                    "max_results": {"type": "integer", "description": "1-8, default 5"},
                },
                "required": ["query"],
            },
            web_search,
            icon="🔎",
        ),
        Tool(
            "fetch_page",
            "Read the main text of a web page (for example a search result) to get details.",
            {
                "type": "object",
                "properties": {"url": {"type": "string", "description": "http(s) URL"}},
                "required": ["url"],
            },
            fetch_page,
            icon="📄",
        ),
        Tool(
            "wikipedia",
            "Get the summary of the best matching Wikipedia article.",
            {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "topic to look up"},
                    "lang": {"type": "string", "description": "language code, default en"},
                },
                "required": ["query"],
            },
            wikipedia,
            icon="📚",
        ),
        Tool(
            "calculator",
            "Evaluate an arithmetic expression exactly, e.g. '1499 * 12 * 0.82' or 'sqrt(2) * 10'.",
            {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
            calculator,
            icon="🧮",
        ),
        Tool(
            "current_time",
            "Get the current date and time on the user's computer.",
            {"type": "object", "properties": {}},
            current_time,
            icon="🕒",
        ),
    ]
    return {t.name: t for t in tools}
