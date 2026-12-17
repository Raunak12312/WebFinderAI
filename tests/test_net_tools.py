from __future__ import annotations

import pytest

from webfinder import net
from webfinder.tools import (
    Sources,
    calculator,
    current_time,
    default_tools,
    fetch_page,
    safe_eval,
    web_search,
    wikipedia,
)

from .conftest import resolver

# ----------------------------------------------------------------- URL safety


@pytest.mark.parametrize(
    "url",
    [
        "file:///C:/Windows/win.ini",
        "ftp://example.com/x",
        "http://127.0.0.1:8080/",
        "http://localhost/",
        "http://[::1]/",
        "http://192.168.1.1/admin",
        "http://10.1.2.3/",
        "http://169.254.169.254/latest/meta-data/",
        "https://intranet.example.com/",  # public-looking name, private address
        "http://0.0.0.0/",
        "not a url",
    ],
)
def test_blocked_urls(url) -> None:
    with pytest.raises(net.BlockedURL):
        net.check_url(url, resolver)


def test_public_url_allowed() -> None:
    assert net.check_url("https://example.com/release", resolver).host == "example.com"
    assert net.check_url("https://93.184.216.34/", resolver).host == "93.184.216.34"


def test_fetch_follows_safe_redirects_and_blocks_private_ones(ctx) -> None:
    page = net.fetch("https://redirect.example.com/", ctx.client, resolver)
    assert page.url == "https://example.com/release" and "Release 9.9" in page.text
    with pytest.raises(net.BlockedURL, match="private or local"):
        net.fetch("https://evil.example.com/", ctx.client, resolver)


def test_fetch_caps_size(ctx) -> None:
    page = net.fetch("https://example.com/big", ctx.client, resolver, max_bytes=1000)
    assert page.truncated and len(page.text) == 1000


# ----------------------------------------------------------------- tools


def test_web_search_numbers_and_dedupes_sources(ctx) -> None:
    out = web_search({"query": "release 9.9"}, ctx)
    assert "[1] Release 9.9 notes" in out and "[2] Docs" in out and "[3]" not in out
    assert [s.url for s in ctx.sources.items] == ["https://example.com/release", "https://docs.example.org/guide"]
    assert "No results" in web_search({"query": "nothing here"}, ctx)
    with pytest.raises(ValueError, match="query"):
        web_search({"query": "  "}, ctx)


def test_fetch_page_extracts_main_text(ctx) -> None:
    web_search({"query": "release"}, ctx)
    out = fetch_page({"url": "https://example.com/release"}, ctx)
    assert out.startswith("[1] Release notes 9.9")  # same source number as the search result
    assert "new scheduler" in out and "tracking" not in out  # scripts removed
    assert "HTTP 404" in fetch_page({"url": "https://example.com/missing"}, ctx)
    assert "cannot read" in fetch_page({"url": "https://example.com/file.zip"}, ctx)


def test_wikipedia(ctx) -> None:
    out = wikipedia({"query": "kubernetes"}, ctx)
    assert "container orchestration" in out and "https://en.wikipedia.org/wiki/Kubernetes" in out
    with pytest.raises(ValueError, match="language code"):
        wikipedia({"query": "x", "lang": "en.evil.com/"}, ctx)


def test_calculator_is_safe() -> None:
    assert safe_eval("1499 * 12 * 0.82") == pytest.approx(14750.16)
    assert safe_eval("sqrt(16) + 2^3") == 12
    assert safe_eval("round(pi, 2)") == 3.14
    for bad in ["__import__('os').system('dir')", "().__class__", "open('x')", "9**99999", "a + 1"]:
        with pytest.raises((ValueError, SyntaxError)):
            safe_eval(bad)
    assert calculator({"expression": "10/4"}, None) == "10/4 = 2.5"
    assert calculator({"expression": "6*7"}, None) == "6*7 = 42"


def test_current_time(ctx) -> None:
    assert current_time({}, ctx) == "Now: Thursday, 17 December 2026, 09:30 (IST)"


def test_sources_cited_in_order() -> None:
    s = Sources()
    for i in range(3):
        s.add(f"t{i}", f"https://example.com/{i}")
    assert [x.n for x in s.cited("B is true [3], A too [1][3]. Not [9].")] == [3, 1]


def test_tool_schemas() -> None:
    tools = default_tools()
    assert set(tools) == {"web_search", "fetch_page", "wikipedia", "calculator", "current_time"}
    for tool in tools.values():
        schema = tool.schema()
        assert schema["type"] == "function" and schema["function"]["parameters"]["type"] == "object"


def test_web_search_also_reads_the_top_result(ctx) -> None:
    out = web_search({"query": "release 9.9"}, ctx)
    assert "Text of result [1]" in out and "new scheduler" in out  # from the page, not the snippet
    from webfinder.agent import summarize_result

    assert summarize_result("web_search", out) == "2 results · read [1]"
    ctx.read_top_result = False
    assert "Text of result" not in web_search({"query": "release 9.9"}, ctx)
