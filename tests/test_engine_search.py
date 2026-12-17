"""The llama.cpp engine's template rendering, engine choice, parallel web search, the prompt."""

from __future__ import annotations

import time

import pytest

from webfinder import llm as llm_module
from webfinder import tools

# A cut-down Qwen-style chat template with tool support, like the one stored in the GGUF file.
TEMPLATE = (
    "{%- if tools %}<|im_start|>system\nTools:\n{%- for tool in tools %}\n{{ tool | tojson }}{%- endfor %}"
    "<|im_end|>\n{%- endif %}"
    "{%- for m in messages %}"
    "{%- if m.role == 'assistant' and m.tool_calls %}<|im_start|>assistant\n"
    '{%- for c in m.tool_calls %}<tool_call>\n{"name": "{{ c.function.name }}", "arguments": '
    "{{ c.function.arguments | tojson }}}\n</tool_call>{%- endfor %}<|im_end|>\n"
    "{%- elif m.role == 'tool' %}<|im_start|>user\n<tool_response>\n{{ m.content }}\n</tool_response><|im_end|>\n"
    "{%- else %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endif %}"
    "{%- endfor %}{%- if add_generation_prompt %}<|im_start|>assistant\n{%- endif %}"
)


def test_render_chat_template_with_tools() -> None:
    messages = [
        {"role": "user", "content": "Is ₹ shown?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "function": {"name": "web_search", "arguments": {"query": "₹"}}}],
        },
        {"role": "tool", "name": "web_search", "content": "[1] result"},
    ]
    schema = [{"type": "function", "function": {"name": "web_search", "parameters": {"type": "object"}}}]
    out = llm_module.render_chat_template(TEMPLATE, messages, schema)
    assert '"name": "web_search"' in out and '{"query": "₹"}' in out  # non-ASCII kept, not escaped
    assert "<tool_response>\n[1] result" in out and out.rstrip().endswith("<|im_start|>assistant")
    assert "Tools:" not in llm_module.render_chat_template(TEMPLATE, messages[:1], None)


def test_template_cannot_escape_the_sandbox() -> None:
    from jinja2.exceptions import SecurityError

    with pytest.raises(SecurityError):
        llm_module.render_chat_template("{{ ''.__class__.__mro__[1].__subclasses__() }}", [], None)


def test_load_llm_picks_engine_by_folder(tmp_path, monkeypatch) -> None:
    picked = []
    monkeypatch.setattr(llm_module, "GGUFLLM", lambda path, **kw: picked.append(("gguf", path)) or "gguf")
    monkeypatch.setattr(llm_module, "LocalLLM", lambda path, **kw: picked.append(("hf", path)) or "hf")
    gguf_dir, hf_dir = tmp_path / "g", tmp_path / "h"
    gguf_dir.mkdir()
    hf_dir.mkdir()
    (gguf_dir / "model-q4_k_m.gguf").write_bytes(b"GGUF")
    (hf_dir / "config.json").write_text("{}")
    assert llm_module.load_llm(gguf_dir) == "gguf" and llm_module.load_llm(hf_dir) == "hf"


def test_parallel_search_returns_the_first_good_engine(monkeypatch) -> None:
    delays = {"google": 3.0, "bing": 0.1, "yahoo": 0.05, "duckduckgo": 0.0}

    class FakeDDGS:
        def text(self, query, max_results, backend):
            time.sleep(delays[backend])
            if backend == "duckduckgo":
                raise RuntimeError("No results found.")
            if backend == "yahoo":
                return [{"title": "bad", "href": "/go/v1/abc", "body": ""}]  # relative link: skipped
            return [{"title": f"{backend} hit", "href": f"https://{backend}.example/x", "body": "b"}]

    import ddgs

    monkeypatch.setattr(ddgs, "DDGS", FakeDDGS)
    started = time.perf_counter()
    results = tools.ddg_search("q", 3)
    assert results[0]["engine"] == "bing" and time.perf_counter() - started < 1.5  # did not wait for google


def test_prompt_has_emoji_and_colours(monkeypatch) -> None:
    from webfinder import console

    monkeypatch.setenv("WT_SESSION", "1")
    assert console.prompt_text() == "🌐 webfinderai ❯ "
    assert (
        "[bold #00d7ff]🌐[/]" in console.prompt_markup()
        and "<style fg='#ff5fd7'><b>❯</b></style>" in console.prompt_html()
    )


def test_clean_title() -> None:
    assert tools.clean_title("2026 FIFA World Cup final - Wikipedia2026 FIFA World Cup - WikipediaT...") == (
        "2026 FIFA World Cup final - Wikipedia"
    )
    for keep in ["Releases - Kubernetes", "Kubernetes v1.37 - Garhwal Release - Kubernetes Blog", "A &amp; B"]:
        assert tools.clean_title(keep) == keep.replace("&amp;", "&")


def test_prompt_arrow_falls_back_in_the_classic_console(monkeypatch) -> None:
    from webfinder import console

    monkeypatch.setattr(console.os, "name", "nt")
    monkeypatch.delenv("WT_SESSION", raising=False)
    monkeypatch.delenv("TERM_PROGRAM", raising=False)
    assert console.prompt_text() == "🌐  webfinderai » "  # ❯ is missing from the classic console's fonts
