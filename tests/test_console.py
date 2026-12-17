from __future__ import annotations

import io

import pytest
from rich.console import Console

from webfinder import process
from webfinder.console import App, glyph, is_classic_console, logo

from .conftest import call, say


@pytest.fixture
def app_for(make_agent):
    def build(*replies):
        out = io.StringIO()
        app = App(make_agent(*replies), Console(file=out, width=120, color_system=None, highlight=False))
        return app, out

    return build


def test_question_shows_tools_answer_and_sources(app_for) -> None:
    app, out = app_for(
        call("web_search", query="release 9.9"),
        call("fetch_page", url="https://example.com/release"),
        say("**Version 9.9** was released on 1 December 2026 [1]."),
    )
    assert app.handle("what is new in release 9.9?") is True
    text = out.getvalue()
    assert "web_search" in text and "fetch_page" in text and "✓ 2 results" in text  # duplicates removed
    assert "Version 9.9 was released" in text and "Sources" in text and "https://example.com/release" in text
    assert "2 tool calls" in text and "tok/s" in text
    assert len(app.history) == 1


def test_commands(app_for) -> None:
    app, out = app_for(say("Hi!"), say("A GPU runs many small calculations in parallel. " * 5))
    for line in ["help", "tools", "model", "gpu", "sources", "history", "ask hello", "history", "bench", "new"]:
        assert app.handle(line) is True
    text = out.getvalue()
    for expected in [
        "Commands",
        "Tools the model can call",
        "fake-model",
        "Fake GPU",
        "No sources yet",
        "Nothing yet",
        "This session",
        "tokens / second",
        "New conversation",
    ]:
        assert expected in text, expected


def test_search_and_read_without_the_model(app_for) -> None:
    app, out = app_for()
    app.handle("search release 9.9")
    app.handle("read https://example.com/release")
    app.handle("sources")
    app.handle("read http://127.0.0.1/")
    text = out.getvalue()
    assert "Web results: release 9.9" in text and "Docs" in text
    assert "new scheduler" in text and "Sources in this conversation" in text
    assert "oops" in text and "private or local" in text


def test_errors_keep_the_console_alive(app_for) -> None:
    app, out = app_for()
    assert app.handle("ask") is True and app.handle("search") is True
    assert app.handle("what now?") is True  # the fake model has no reply left: shown as an error
    assert app.handle("bye") is False and app.handle("BYE") is False
    assert app.handle("quit") is False and app.handle("exit") is False  # still accepted
    assert out.getvalue().count("oops") == 3


def test_logo_and_glyphs(monkeypatch) -> None:
    assert "█" in logo().plain
    monkeypatch.setattr("webfinder.console.os.name", "nt")
    monkeypatch.delenv("WT_SESSION", raising=False)
    monkeypatch.delenv("TERM_PROGRAM", raising=False)
    assert is_classic_console() and glyph("🔎") == "🔎 "
    monkeypatch.setenv("WT_SESSION", "1")
    assert glyph("🔎") == "🔎"


def test_process_name_helpers(tmp_path, monkeypatch) -> None:
    assert process.is_named_process(r"C:\x\WebFinderAI.exe") and not process.is_named_process("/usr/bin/python3")
    monkeypatch.setattr(process.os, "name", "nt")
    monkeypatch.setattr(process.sys, "executable", r"C:\venv\Scripts\python.exe")
    monkeypatch.setattr(process.sys, "prefix", r"C:\venv")
    monkeypatch.setattr(process.sys, "base_prefix", r"C:\python")
    assert process.should_relaunch({}) and not process.should_relaunch({"WEBFINDERAI_KEEP_PYTHON": "1"})
    base, venv = tmp_path / "base", tmp_path / "venv"
    base.mkdir()
    venv.mkdir()
    (base / "python.exe").write_bytes(b"exe")
    (base / "python311.dll").write_bytes(b"dll")
    exe = process.ensure_executable(venv, base)
    assert exe.name == "WebFinderAI.exe" and (exe.parent / "python311.dll").exists()


def test_help_lists_bye_not_quit(app_for) -> None:
    app, out = app_for()
    app.handle("help")
    text = out.getvalue()
    assert "bye" in text and "Unload the model" in text and "│ quit" not in text


def test_block_cursor_escape_codes() -> None:
    from webfinder.console import set_block_cursor

    terminal = Console(file=io.StringIO(), force_terminal=True)
    set_block_cursor(terminal, True)
    set_block_cursor(terminal, False)
    assert terminal.file.getvalue() == "\x1b[2 q\x1b[0 q"
    piped = Console(file=io.StringIO(), force_terminal=False)
    set_block_cursor(piped, True)
    assert piped.file.getvalue() == ""  # no escape codes when output is not a terminal
