"""A scripted fake model and a fake internet, so tests need no GPU, model download or network."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import httpx
import pytest

from webfinder.agent import Agent
from webfinder.llm import Reply, ToolCall
from webfinder.net import make_client
from webfinder.tools import Sources, ToolContext, default_tools

PUBLIC = {
    "example.com": ["93.184.216.34"],
    "docs.example.org": ["93.184.216.35"],
    "en.wikipedia.org": ["185.15.59.224"],
    "redirect.example.com": ["93.184.216.36"],
    "evil.example.com": ["93.184.216.37"],
    "intranet.example.com": ["10.0.0.5"],
}


def resolver(host: str) -> list[str]:
    from webfinder.net import BlockedURL

    if host not in PUBLIC:
        raise BlockedURL(f"cannot resolve {host}")
    return PUBLIC[host]


ARTICLE = """<!doctype html><html><head><title>Release notes 9.9</title></head><body>
<nav>Home | Docs</nav><article><h1>Release 9.9</h1>
<p>Version 9.9 was released on 1 December 2026. It adds faster startup and a new scheduler.</p>
<p>The scheduler balances GPU jobs across nodes and reduces queueing by 30 percent in tests.</p>
</article><script>var tracking = 1;</script></body></html>"""


def handler(request: httpx.Request) -> httpx.Response:
    host, path = request.url.host, request.url.path
    if host == "example.com" and path == "/release":
        return httpx.Response(200, text=ARTICLE, headers={"content-type": "text/html; charset=utf-8"})
    if host == "example.com" and path == "/big":
        return httpx.Response(200, text="x" * 50_000, headers={"content-type": "text/plain"})
    if host == "example.com" and path == "/file.zip":
        return httpx.Response(200, content=b"PK\x03\x04", headers={"content-type": "application/zip"})
    if host == "example.com" and path == "/missing":
        return httpx.Response(404, text="not found")
    if host == "redirect.example.com":
        return httpx.Response(302, headers={"location": "https://example.com/release"})
    if host == "evil.example.com":
        return httpx.Response(302, headers={"location": "http://169.254.169.254/latest/meta-data/"})
    if host == "en.wikipedia.org" and path.startswith("/w/rest.php/v1/search/page"):
        return httpx.Response(200, json={"pages": [{"key": "Kubernetes", "title": "Kubernetes"}]})
    if host == "en.wikipedia.org" and path.startswith("/api/rest_v1/page/summary/"):
        return httpx.Response(
            200,
            json={
                "title": "Kubernetes",
                "extract": "Kubernetes is an open-source container orchestration system.",
                "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Kubernetes"}},
            },
        )
    return httpx.Response(500, text=f"unexpected request {request.url}")


def fake_search(query: str, max_results: int) -> list[dict]:
    if "nothing" in query:
        return []
    results = [
        {"title": "Release 9.9 notes", "href": "https://example.com/release", "body": "Version 9.9 is out."},
        {"title": "Docs", "href": "https://docs.example.org/guide", "body": "The guide."},
        {"title": "Release 9.9 notes", "href": "https://example.com/release", "body": "duplicate"},
    ]
    return results[:max_results]


FIXED_NOW = datetime(2026, 12, 17, 9, 30, tzinfo=timezone(timedelta(hours=5, minutes=30), "IST"))


@pytest.fixture
def ctx() -> ToolContext:
    client = make_client(httpx.MockTransport(handler))
    return ToolContext(client=client, sources=Sources(), search=fake_search, resolver=resolver, now=lambda: FIXED_NOW)


class FakeLLM:
    """Replays scripted replies and records what it was asked."""

    name = "fake-model"
    quantization = "none"
    device_name = "Fake GPU"
    context = 4096
    max_new_tokens = 256
    temperature = 0.7

    def __init__(self, replies: list[Reply]) -> None:
        self.replies = list(replies)
        self.calls: list[dict] = []

    def chat(self, messages, tools=None, on_text=None) -> Reply:
        self.calls.append({"messages": [dict(m) for m in messages], "tools": tools})
        if not self.replies:
            raise AssertionError("FakeLLM ran out of scripted replies")
        reply = self.replies.pop(0)
        if on_text and reply.text:
            for word in reply.text.split(" "):
                on_text(word + " ")
        return reply


def say(text: str) -> Reply:
    return Reply(text, [], prompt_tokens=100, completion_tokens=len(text.split()), seconds=0.5)


def call(name: str, **arguments) -> Reply:
    return Reply("", [ToolCall(name, arguments)], prompt_tokens=100, completion_tokens=20, seconds=0.2)


@pytest.fixture
def make_agent(ctx):
    def build(*replies: Reply, max_steps: int = 6) -> Agent:
        return Agent(FakeLLM(list(replies)), default_tools(), ctx, max_steps=max_steps)

    return build
