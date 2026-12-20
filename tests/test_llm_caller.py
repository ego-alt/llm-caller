"""Unit tests for the shared LLM transport. The SDK is faked; no network."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import anthropic
import httpx
import pytest

import llm_caller
from llm_caller import (
    LLMError,
    available,
    complete,
    enabled,
    settings,
    text,
    tool_input,
)


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for var in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(llm_caller, "_cool_off", llm_caller._CoolOff())


@pytest.fixture
def create(monkeypatch):
    """A configured caller whose SDK client is a fake; returns the fake's messages.create."""
    monkeypatch.setenv("LLM_API_KEY", "k")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    client = MagicMock()
    client.messages.create.return_value = SimpleNamespace(content=[])
    monkeypatch.setattr(llm_caller, "_client", lambda *a: client)
    return client.messages.create


def _unreachable():
    return anthropic.APIConnectionError(request=httpx.Request("POST", "http://mini/v1/messages"))


def _status(code):
    response = httpx.Response(code, request=httpx.Request("POST", "http://mini/v1/messages"))
    return anthropic.APIStatusError("status", response=response, body=None)


def _fail(times):
    for _ in range(times):
        with pytest.raises(LLMError):
            complete(messages=[])


def test_settings_come_from_the_environment(monkeypatch):
    assert settings().base_url == "https://api.anthropic.com" and not enabled()
    monkeypatch.setenv("LLM_API_KEY", "k")
    assert not enabled(), "a key alone isn't enough"
    monkeypatch.setenv("LLM_MODEL", "qwen4-35b-a3b")
    monkeypatch.setenv("LLM_BASE_URL", "http://100.121.233.21:8000")
    assert settings() == llm_caller.Settings("k", "qwen4-35b-a3b", "http://100.121.233.21:8000")
    assert enabled() and available()


@pytest.mark.parametrize("missing", ["LLM_API_KEY", "LLM_MODEL"])
def test_complete_says_what_isnt_set(create, monkeypatch, missing):
    monkeypatch.delenv(missing)
    with pytest.raises(LLMError, match=missing):
        complete(messages=[])
    assert not create.called


def test_the_sdk_client_has_the_timeouts_and_is_reused():
    c = llm_caller._client("k", "http://localhost:9999", 30.0)
    assert (c.base_url.host, c.base_url.port) == ("localhost", 9999)
    assert (c.timeout.read, c.timeout.connect, c.max_retries) == (30.0, llm_caller.CONNECT_TIMEOUT, llm_caller.MAX_RETRIES)
    assert llm_caller._client("k", "http://localhost:9999", 30.0) is c


def test_complete_sends_only_what_is_given(create):
    complete(system="s", messages=[{"role": "user", "content": "u"}])
    assert create.call_args.kwargs == {"model": "test-model", "system": "s", "messages": [{"role": "user", "content": "u"}], "max_tokens": 1000}


def test_complete_passes_tools_temperature_and_a_model_of_its_own(create):
    tools, choice = [{"name": "t", "input_schema": {}}], {"type": "tool", "name": "t"}
    complete(messages=[], tools=tools, tool_choice=choice, temperature=0, model="other")
    kw = create.call_args.kwargs
    assert (kw["tools"], kw["tool_choice"], kw["temperature"], kw["model"]) == (tools, choice, 0, "other")


def test_errors_become_llm_errors(create):
    create.side_effect = anthropic.AnthropicError("boom")
    with pytest.raises(LLMError, match="boom"):
        complete(messages=[])


def test_a_server_that_stops_answering_is_left_alone_for_a_while(create, monkeypatch):
    create.side_effect = _unreachable()
    _fail(llm_caller.FAILURES)
    assert create.call_count == llm_caller.FAILURES and not available()
    with pytest.raises(LLMError, match="isn't answering"):
        complete(messages=[])
    assert create.call_count == llm_caller.FAILURES, "not tried while it's left alone"

    monkeypatch.setattr(llm_caller._cool_off, "_until", 0.0)   # the cool-off is over
    create.side_effect = None
    complete(messages=[])
    assert available()


def test_server_errors_count_and_any_answer_starts_the_count_again(create):
    create.side_effect = [_status(503), _status(500), _status(400), _status(502), _status(502)]
    _fail(5)
    assert available(), "the 400 was an answer: two in a row since"


def test_text_and_tool_input():
    message = SimpleNamespace(content=[
        SimpleNamespace(type="thinking", thinking="hmm"),
        SimpleNamespace(type="text", text="Hello, "),
        SimpleNamespace(type="tool_use", name="t", input={"a": 1}),
        SimpleNamespace(type="text", text="world"),
    ])
    assert text(message) == "Hello, world"
    assert tool_input(message, "t") == {"a": 1}
    assert tool_input(message, "other") is None and text(SimpleNamespace(content=None)) == ""
