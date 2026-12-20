"""One configured LLM client for the home stack's apps.

Everything is configured by environment; nothing here is hardcoded:

    ANTHROPIC_API_KEY   the feature switch — any value turns calls on
    ANTHROPIC_BASE_URL  where calls go (default https://api.anthropic.com;
                        on the home stack, the mini's Splash server)
    LLM_MODEL           the model id the endpoint serves (e.g. qwen4-35b-a3b)

Transport only — prompts, tools and fallbacks stay with each app. Calls are
sequential (no Batches API), so the local server and Anthropic cloud behave
the same; the Anthropic SDK speaks both, and Splash serves /v1/messages.
"""
from __future__ import annotations

import os

import anthropic

DEFAULT_BASE_URL = "https://api.anthropic.com"


class LLMError(Exception):
    """Any LLM failure an app turns into a friendly error or a fallback."""


def endpoint() -> str:
    """Where calls go: ANTHROPIC_BASE_URL, or Anthropic's cloud API."""
    return os.getenv("ANTHROPIC_BASE_URL", DEFAULT_BASE_URL)


def enabled() -> bool:
    """True when an API key is set — the apps' feature switch."""
    return bool(os.getenv("ANTHROPIC_API_KEY"))


def model(default: str | None = None) -> str:
    """The model to call: LLM_MODEL, else `default`, else LLMError."""
    name = os.getenv("LLM_MODEL") or default
    if not name:
        raise LLMError("LLM_MODEL is not set")
    return name


def client() -> anthropic.Anthropic:
    """A configured client for endpoint(); LLMError when no key is set."""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise LLMError("ANTHROPIC_API_KEY is not set")
    return anthropic.Anthropic(api_key=api_key, base_url=endpoint())


def complete(
    *,
    system: str | None = None,
    messages: list,
    max_tokens: int = 1000,
    temperature: float = 0.7,
    tools: list | None = None,
    tool_choice: dict | None = None,
):
    """One sequential messages.create call; SDK errors become LLMError.

    The model is resolved per call, so an LLM_MODEL change applies without a
    restart. Returns the SDK's Message.
    """
    kwargs: dict = {
        "model": model(),
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if system is not None:
        kwargs["system"] = system
    if tools is not None:
        kwargs["tools"] = tools
    if tool_choice is not None:
        kwargs["tool_choice"] = tool_choice
    try:
        return client().messages.create(**kwargs)
    except anthropic.AnthropicError as e:
        raise LLMError(str(e)) from e


def tool_input(message, name: str) -> dict | None:
    """The input of the first tool_use block called `name`, or None."""
    for block in getattr(message, "content", None) or []:
        if getattr(block, "type", None) == "tool_use" and block.name == name:
            return block.input
    return None