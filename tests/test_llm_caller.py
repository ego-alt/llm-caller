"""Unit tests for the shared LLM transport. The SDK is faked; no network."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import anthropic
import pytest

import llm_caller
from llm_caller import LLMError, complete, enabled, endpoint, model, tool_input


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "LLM_MODEL"):
        monkeypatch.delenv(var, raising=False)


def test_enabled_follows_the_api_key(monkeypatch):
    assert not enabled()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    assert enabled()


def test_endpoint_defaults_to_anthropic(monkeypatch):
    assert endpoint() == "https://api.anthropic.com"
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://100.121.233.21:8000")
    assert endpoint() == "http://100.121.233.21:8000"


def test_model_prefers_env_then_default(monkeypatch):
    with pytest.raises(LLMError, match="LLM_MODEL"):
        model()
    assert model("claude-sonnet-5-5") == "claude-sonnet-5-5"
    monkeypatch.setenv("LLM_MODEL", "qwen4-35b-a3b")
    assert model() == "qwen4-35b-a3b"
    assert model("claude-sonnet-5-5") == "qwen4-35b-a3b"


def test_client_without_a_key_raises():
    with pytest.raises(LLMError, match="ANTHROPIC_API_KEY"):
        llm_caller.client()


def test_client_reads_key_and_endpoint(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://localhost:9999")
    c = llm_caller.client()
    assert c.base_url.host == "localhost"
    assert c.base_url.port == 9999


def test_complete_resolves_model_per_call_and_wraps_errors(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "test-model")
    fake = MagicMock()
    fake.messages.create.return_value = SimpleNamespace(content=[])
    monkeypatch.setattr(llm_caller, "client", lambda: fake)

    complete(system="s", messages=[{"role": "user", "content": "u"}])
    kw = fake.messages.create.call_args.kwargs
    assert kw["model"] == "test-model"
    assert kw["system"] == "s"
    assert kw["messages"] == [{"role": "user", "content": "u"}]
    assert "tools" not in kw and "tool_choice" not in kw

    fake.messages.create.side_effect = anthropic.AnthropicError("boom")
    with pytest.raises(LLMError, match="boom"):
        complete(system="s", messages=[])


def test_complete_passes_tools_through(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "test-model")
    fake = MagicMock()
    fake.messages.create.return_value = SimpleNamespace(content=[])
    monkeypatch.setattr(llm_caller, "client", lambda: fake)
    tools = [{"name": "t", "input_schema": {}}]
    choice = {"type": "tool", "name": "t"}
    complete(system="s", messages=[], tools=tools, tool_choice=choice)
    kw = fake.messages.create.call_args.kwargs
    assert kw["tools"] == tools and kw["tool_choice"] == choice


def test_tool_input_finds_the_named_block():
    msg = SimpleNamespace(content=[
        SimpleNamespace(type="text", text="hi"),
        SimpleNamespace(type="tool_use", name="record_stories", input={"a": 1}),
    ])
    assert tool_input(msg, "record_stories") == {"a": 1}
    assert tool_input(msg, "other") is None
    assert tool_input(SimpleNamespace(content=[]), "x") is None
    assert tool_input(object(), "x") is None