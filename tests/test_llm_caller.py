"""Unit tests for the shared LLM transport. The SDK client is faked; no network."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import anthropic
import httpx
import pytest

import llm_caller
from llm_caller import (
    LLMError,
    Unreachable,
    available,
    complete,
    enabled,
    settings,
    stream,
    tool_input,
)

SETTINGS = {"LLM_BASE_URL": "http://mini:8000", "LLM_API_KEY": "k", "LLM_MODEL": "test-model"}


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for var in SETTINGS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(llm_caller, "_cool_off", llm_caller._CoolOff())


@pytest.fixture
def client(monkeypatch):
    """A configured caller whose SDK client is a fake."""
    for var, value in SETTINGS.items():
        monkeypatch.setenv(var, value)
    fake = MagicMock()
    fake.messages.create.return_value = SimpleNamespace(content=[])
    fake.messages.stream.return_value.__enter__.return_value.text_stream = iter(["Hel", "lo"])
    monkeypatch.setattr(llm_caller.anthropic, "Anthropic", lambda **kw: fake)
    return fake


def _unreachable():
    return anthropic.APIConnectionError(request=httpx.Request("POST", "http://mini/v1/messages"))


def _status(code):
    response = httpx.Response(code, request=httpx.Request("POST", "http://mini/v1/messages"))
    return anthropic.APIStatusError("status", response=response, body=None)


def _fail(times):
    for _ in range(times):
        with pytest.raises(LLMError):
            complete(messages=[])


def test_settings_need_all_three(monkeypatch):
    assert not enabled()
    monkeypatch.setenv("LLM_API_KEY", "k")
    monkeypatch.setenv("LLM_MODEL", "qwen4-35b-a3b")
    assert not enabled(), "no server: nothing goes to a default one"
    monkeypatch.setenv("LLM_BASE_URL", "http://100.121.233.21:8000")
    assert settings() == llm_caller.Settings("http://100.121.233.21:8000", "k", "qwen4-35b-a3b")
    assert enabled() and available()


@pytest.mark.parametrize("missing", list(SETTINGS))
def test_calls_say_what_isnt_set(client, monkeypatch, missing):
    monkeypatch.delenv(missing)
    with pytest.raises(LLMError, match=missing):
        complete(messages=[])
    with pytest.raises(LLMError, match=missing):
        next(stream(messages=[]))
    assert not client.messages.create.called and not client.messages.stream.called


def test_the_sdk_client_has_the_timeouts_and_no_retries(monkeypatch):
    for var, value in SETTINGS.items():
        monkeypatch.setenv(var, value)
    c, request = llm_caller._prepare(None, 30, messages=[], system=None)
    assert (c.base_url.host, c.base_url.port) == ("mini", 8000)
    assert (c.timeout.read, c.timeout.connect, c.max_retries) == (30, llm_caller.CONNECT_TIMEOUT, 0)
    assert request == {"model": "test-model", "messages": []}


def test_complete_sends_only_what_is_given(client):
    complete(system="s", messages=[{"role": "user", "content": "u"}])
    assert client.messages.create.call_args.kwargs == {"model": "test-model", "system": "s", "messages": [{"role": "user", "content": "u"}], "max_tokens": 1000}


def test_complete_passes_tools_temperature_and_a_model_of_its_own(client):
    tools, choice = [{"name": "t", "input_schema": {}}], {"type": "tool", "name": "t"}
    complete(messages=[], tools=tools, tool_choice=choice, temperature=0, model="other")
    kw = client.messages.create.call_args.kwargs
    assert (kw["tools"], kw["tool_choice"], kw["temperature"], kw["model"]) == (tools, choice, 0, "other")


def test_stream_yields_the_pieces_and_closes_the_request(client):
    assert list(stream(system="s", messages=[])) == ["Hel", "lo"]
    assert client.messages.stream.call_args.kwargs == {"model": "test-model", "system": "s", "messages": [], "max_tokens": 1000}
    assert client.messages.stream.return_value.__exit__.called
    assert client.__exit__.called


def test_stopping_a_stream_early_closes_the_request(client):
    pieces = stream(messages=[])
    assert next(pieces) == "Hel"
    pieces.close()
    assert client.messages.stream.return_value.__exit__.called


def test_errors_become_llm_errors(client):
    client.messages.create.side_effect = anthropic.AnthropicError("boom")
    with pytest.raises(LLMError, match="boom"):
        complete(messages=[])
    client.messages.stream.side_effect = _unreachable()
    with pytest.raises(LLMError, match="Connection error"):
        list(stream(messages=[]))


def test_a_server_that_stops_answering_is_left_alone_for_a_while(client, monkeypatch):
    client.messages.create.side_effect = _unreachable()
    _fail(llm_caller.FAILURES)
    assert client.messages.create.call_count == llm_caller.FAILURES and not available()
    with pytest.raises(LLMError, match="isn't answering"):
        complete(messages=[])
    with pytest.raises(LLMError, match="isn't answering"):
        next(stream(messages=[]))
    assert client.messages.create.call_count == llm_caller.FAILURES and not client.messages.stream.called

    monkeypatch.setattr(llm_caller._cool_off, "_until", 0.0)   # the cool-off is over
    client.messages.create.side_effect = None
    complete(messages=[])
    assert available()


def test_no_answer_is_unreachable_and_a_refusal_isnt(client, monkeypatch):
    for error in (_unreachable(), _status(503)):
        client.messages.create.side_effect = error
        with pytest.raises(Unreachable):
            complete(messages=[])
    client.messages.create.side_effect = _status(400)
    with pytest.raises(LLMError) as refused:
        complete(messages=[])
    assert not isinstance(refused.value, Unreachable)
    monkeypatch.delenv("LLM_MODEL")
    with pytest.raises(LLMError) as not_set_up:
        complete(messages=[])
    assert not isinstance(not_set_up.value, Unreachable)


def test_cooling_off_is_unreachable(client):
    client.messages.create.side_effect = _unreachable()
    _fail(llm_caller.FAILURES)
    with pytest.raises(Unreachable, match="isn't answering"):
        complete(messages=[])


def test_server_errors_count_and_any_answer_starts_the_count_again(client):
    client.messages.create.side_effect = [_status(503), _status(500), _status(400), _status(502), _status(502)]
    _fail(5)
    assert available(), "the 400 was an answer: two in a row since"


def test_tool_input():
    message = SimpleNamespace(content=[
        SimpleNamespace(type="text", text="Hello, "),
        SimpleNamespace(type="tool_use", name="t", input={"a": 1}),
        SimpleNamespace(type="text", text="world"),
    ])
    assert tool_input(message, "t") == {"a": 1}
    assert tool_input(message, "other") is None and tool_input(SimpleNamespace(content=None), "t") is None


class _Now:
    """A thread that runs at once."""

    def __init__(self, target, daemon):
        self.start = target


def test_the_dashboard_hears_of_each_answer(client, monkeypatch):
    sent = []

    def urlopen(request, timeout):
        sent.append((request.full_url, json.loads(request.data), request.get_header("X-internal-auth")))
        raise OSError("the dashboard is off")

    monkeypatch.setattr(llm_caller.threading, "Thread", _Now)
    monkeypatch.setattr(llm_caller.urllib.request, "urlopen", urlopen)
    message = SimpleNamespace(content=[], usage=SimpleNamespace(input_tokens=32, cache_read_input_tokens=896, output_tokens=3))
    client.messages.create.return_value = message
    client.messages.stream.return_value.__enter__.return_value.get_final_message.return_value = message
    complete(messages=[])
    assert not sent, "outside the stack nothing is reported"
    monkeypatch.setenv("APPLICATION_ROOT", "/library")
    monkeypatch.setenv("INTERNAL_AUTH_SECRET", "s")
    assert complete(messages=[]) is message
    assert "".join(stream(messages=[])) == "Hello"
    report = ("http://dashboard:8000/models/calls", {"app": "library", "input": 928, "cached": 896, "output": 3}, "s")
    assert sent == [report, report]
