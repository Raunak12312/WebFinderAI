from __future__ import annotations

import pytest

from webfinder.llm import VisibleText, parse_tool_calls

from .conftest import call, say

# ----------------------------------------------------------------- parsing model output


def test_parse_tool_calls() -> None:
    text, calls = parse_tool_calls(
        'Let me check.\n<tool_call>\n{"name": "web_search", "arguments": {"query": "k8s"}}\n</tool_call>'
        '<tool_call>{"name": "calculator", "arguments": "{\\"expression\\": \\"2+2\\"}"}</tool_call><|im_end|>'
    )
    assert text == "Let me check."
    assert [(c.name, c.arguments) for c in calls] == [
        ("web_search", {"query": "k8s"}),
        ("calculator", {"expression": "2+2"}),
    ]
    assert parse_tool_calls("plain answer<|im_end|>") == ("plain answer", [])
    assert parse_tool_calls("<tool_call>{not json}</tool_call>")[1] == []
    _, unclosed = parse_tool_calls('<tool_call>{"name": "current_time", "arguments": {}}')
    assert unclosed[0].name == "current_time"


def test_visible_text_hides_tool_markup() -> None:
    shown: list[str] = []
    v = VisibleText(shown.append)
    for chunk in ["Hello ", "wor", "ld <", 'tool_call>{"name":', ' "x"}</tool_call>']:
        v.feed(chunk)
    v.close()
    assert "".join(shown) == "Hello world "
    shown.clear()
    v = VisibleText(shown.append)
    for chunk in ["2 < 3 is true", " and done<|im_end|>"]:
        v.feed(chunk)
    v.close()
    assert "".join(shown) == "2 < 3 is true and done"


# ----------------------------------------------------------------- agent loop


def test_agent_uses_tools_then_answers_with_sources(make_agent) -> None:
    agent = make_agent(
        call("web_search", query="release 9.9"),
        call("fetch_page", url="https://example.com/release"),
        say("Version 9.9 came out on 1 December 2026 with a new scheduler [1]."),
    )
    started, ended, streamed = [], [], []
    from webfinder.agent import Events

    answer = agent.ask(
        "what is new in 9.9?",
        Events(on_text=streamed.append, on_tool_start=lambda n, a: started.append(n), on_tool_end=ended.append),
    )
    assert started == ["web_search", "fetch_page"] and all(r.ok for r in ended)
    assert "".join(streamed).strip() == answer.text
    assert [s.url for s in answer.sources] == ["https://example.com/release"]
    assert answer.model_calls == 3 and answer.completion_tokens > 0
    roles = [m["role"] for m in agent.messages]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "tool", "assistant"]
    assert "Thursday, 17 December 2026" in agent.messages[0]["content"]
    # the model saw the tool schemas and the page text
    assert {t["function"]["name"] for t in agent.llm.calls[0]["tools"]} >= {"web_search", "fetch_page"}
    assert "new scheduler" in agent.llm.calls[2]["messages"][-1]["content"]


def test_tool_errors_go_back_to_the_model(make_agent) -> None:
    agent = make_agent(
        call("fetch_page", url="http://192.168.1.1/"),
        call("launch_rockets"),
        say("I could not read that page."),
    )
    answer = agent.ask("read my router page")
    tool_messages = [m["content"] for m in agent.messages if m["role"] == "tool"]
    assert tool_messages[0].startswith("Blocked:") and "unknown tool 'launch_rockets'" in tool_messages[1]
    assert [r.ok for r in answer.tool_runs] == [False, False]


def test_last_step_has_no_tools_and_forces_an_answer(make_agent) -> None:
    agent = make_agent(call("current_time"), call("current_time"), say("It is 09:30."), max_steps=3)
    answer = agent.ask("time?")
    assert answer.text == "It is 09:30."
    assert agent.llm.calls[-1]["tools"] is None
    assert agent.llm.calls[-1]["messages"][-1]["content"].startswith("Answer now")
    assert not any(m["role"] == "system" and m["content"].startswith("Answer now") for m in agent.messages)


def test_empty_answer_gets_a_fallback(make_agent) -> None:
    assert "could not put together" in make_agent(say("")).ask("?").text


def test_interrupted_question_leaves_conversation_unchanged(make_agent) -> None:
    agent = make_agent(say("Hi!"))
    agent.ask("hello")
    before = list(agent.messages)
    agent.llm.replies = []  # the next model call fails like a Ctrl+C would

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    agent.llm.chat = interrupted
    with pytest.raises(KeyboardInterrupt):
        agent.ask("second question")
    assert agent.messages == before


def test_follow_up_questions_keep_context_and_shrink_old_pages(make_agent) -> None:
    agent = make_agent(
        call("fetch_page", url="https://example.com/big"),
        say("It is a big file [1]."),
        say("Yes, the same one [1]."),  # answered from memory: sent back once to check
        say("Yes, the same one [1]."),
    )
    agent.ask("what is in the big file?")
    assert len([m for m in agent.messages if m["role"] == "tool"][0]["content"]) > 5000
    second = agent.ask("is it the same file?")
    assert len([m for m in agent.messages if m["role"] == "tool"][0]["content"]) < 1600  # shortened
    assert second.sources[0].url == "https://example.com/big"


def test_new_conversation_forgets(make_agent) -> None:
    agent = make_agent(call("web_search", query="x"), say("done [1]"))
    agent.ask("search")
    agent.new_conversation()
    assert len(agent.messages) == 1 and not agent.ctx.sources.items


def test_factual_answer_from_memory_is_sent_back_to_check_the_web(make_agent) -> None:
    agent = make_agent(
        say("The RTX 3060 laptop GPU uses 65-100 W."),  # a guess, no tools
        call("web_search", query="RTX 3060 laptop TGP"),
        say("It ranges from 60 W to 115 W [1]."),
    )
    answer = agent.ask("What is the TDP range of the RTX 3060 laptop GPU?")
    assert answer.text == "It ranges from 60 W to 115 W [1]." and len(answer.tool_runs) == 1
    assert "Before answering, check the facts" in agent.llm.calls[1]["messages"][-1]["content"]
    contents = [m["content"] for m in agent.messages]
    assert not any("65-100 W" in c for c in contents)  # the guess is not kept
    assert not any(c.startswith("Before answering") for c in contents)  # nor the nudge


def test_small_talk_is_not_sent_to_the_web(make_agent) -> None:
    from webfinder.agent import needs_research

    assert not needs_research("hi, who are you?") and not needs_research("thanks!") and not needs_research("ok")
    assert needs_research("latest stable python version") and needs_research("Who won the 2026 IPL final?")
    agent = make_agent(say("Hello! I am WebFinderAI."))
    assert agent.ask("hello there friend").model_calls == 1


def test_clean_answer() -> None:
    from webfinder.agent import clean_answer

    raw = (
        "The TGP is up to 115 W [n2][n3]. Some say otherwise [n1].\n\n"
        "[1] https://www.techpowerup.com/x\n[2] https://cpugate.com/y\n- https://thermalstats.com/z\n"
    )
    assert clean_answer(raw) == "The TGP is up to 115 W [2][3]. Some say otherwise [1]."
    assert clean_answer("Answer [1].\n\n**Sources:**\n1. https://a.com") == "Answer [1]."
    assert clean_answer("See https://kubernetes.io for docs.") == "See https://kubernetes.io for docs."


def test_tool_call_with_doubled_braces() -> None:
    # Qwen2.5's GGUF template shows the format as {{"name": ...}} and the model sometimes copies it
    _, calls = parse_tool_calls('<tool_call>\n{{"name": "web_search", "arguments": {"query": "k8s"}}}\n</tool_call>')
    assert [(c.name, c.arguments) for c in calls] == [("web_search", {"query": "k8s"})]


def test_uncited_answer_still_lists_the_pages_it_was_given(make_agent) -> None:
    agent = make_agent(call("web_search", query="release"), say("Version 9.9 is out. See the page here."))
    answer = agent.ask("what is the newest release?")
    assert not answer.cited and [s.url for s in answer.sources] == [
        "https://example.com/release",
        "https://docs.example.org/guide",
    ]
    cited = make_agent(call("web_search", query="release"), say("Version 9.9 is out [1].")).ask("newest release?")
    assert cited.cited and len(cited.sources) == 1


def test_pretty_model_name() -> None:
    from webfinder.llm import pretty_model_name

    assert pretty_model_name("qwen2.5-3b-instruct") == "Qwen2.5-3B-Instruct"


def test_leading_citations_are_moved_or_deduplicated() -> None:
    from webfinder.agent import clean_answer

    assert clean_answer("[2] The final was won by Spain.") == "The final was won by Spain [2]."
    assert clean_answer("[9] The latest version is 1.37 [9].") == "The latest version is 1.37 [9]."
    assert clean_answer("[1][3] Spain won") == "Spain won [1][3]"
