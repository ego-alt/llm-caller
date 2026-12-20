"""One configured LLM client for the home stack's apps.

Configured by environment, read on every call (an .env change needs no code change):

    LLM_API_KEY   the key the server takes
    LLM_MODEL     the model id it serves (e.g. qwen4-35b-a3b)
    LLM_BASE_URL  where calls go: on the home stack, the mini's Splash server
                  (unset, Anthropic's API)

    import llm_caller
    if llm_caller.enabled():
        answer = llm_caller.text(llm_caller.complete(messages=[{"role": "user", "content": "Hi"}]))

Transport only: prompts, tools and fallbacks stay with each app. The client is
the Anthropic SDK, which speaks Splash's /v1/messages.

A server that's off or swamped mustn't hold anyone up. Each call waits at most
TIMEOUT seconds for its answer unless the caller asks for longer, and after
FAILURES calls in a row that don't reach it, calls fail at once for COOL_OFF
seconds before it's tried again (`available()` says which).
"""
from __future__ import annotations

import functools
import os
import threading
import time
from dataclasses import dataclass

import anthropic

ANTHROPIC_API = "https://api.anthropic.com"
TIMEOUT = 60.0          # seconds to wait for an answer; batch tools pass longer
CONNECT_TIMEOUT = 5.0   # seconds to reach the server at all
MAX_RETRIES = 1
FAILURES = 3            # calls in a row that don't reach the server...
COOL_OFF = 300.0        # ...and then this long without trying it


class LLMError(Exception):
    """Any failure; an app turns it into a friendly error or a fallback."""


@dataclass(frozen=True)
class Settings:
    """What the environment says."""

    api_key: str
    model: str
    base_url: str

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            api_key=os.getenv("LLM_API_KEY", ""),
            model=os.getenv("LLM_MODEL", ""),
            base_url=os.getenv("LLM_BASE_URL") or ANTHROPIC_API,
        )

    @property
    def enabled(self) -> bool:
        return bool(self.api_key and self.model)


class _CoolOff:
    """Counts the calls in a row that didn't reach the server; after FAILURES of
    them, says to leave it alone for COOL_OFF seconds."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._misses = 0
        self._until = 0.0

    def remaining(self) -> float:
        """Seconds still to leave it alone (0: calls may go)."""
        return max(0.0, self._until - time.monotonic())

    def record(self, *, reached: bool) -> None:
        with self._lock:
            self._misses = 0 if reached else self._misses + 1
            if self._misses >= FAILURES:
                self._misses, self._until = 0, time.monotonic() + COOL_OFF


_cool_off = _CoolOff()


def settings() -> Settings:
    return Settings.from_env()


def enabled() -> bool:
    """Calls are configured: LLM_API_KEY and LLM_MODEL are both set."""
    return settings().enabled


def available() -> bool:
    """Calls are configured and the server isn't being left alone."""
    return enabled() and not _cool_off.remaining()


def complete(
    *,
    messages: list,
    system: str | None = None,
    max_tokens: int = 1000,
    temperature: float | None = None,
    tools: list | None = None,
    tool_choice: dict | None = None,
    model: str | None = None,
    timeout: float = TIMEOUT,
):
    """One messages.create call (LLM_MODEL unless `model` is given); returns the
    SDK's Message. Arguments left as None aren't sent, so the server's defaults
    apply. Any failure is an LLMError."""
    s = settings()
    model = model or s.model
    if not s.api_key or not model:
        raise LLMError("LLM_API_KEY is not set" if not s.api_key else "LLM_MODEL is not set")
    if wait := _cool_off.remaining():
        raise LLMError(f"{s.base_url} isn't answering; trying it again in {wait:.0f}s")
    optional = {"system": system, "temperature": temperature, "tools": tools, "tool_choice": tool_choice}
    request = {"model": model, "messages": messages, "max_tokens": max_tokens}
    request |= {name: value for name, value in optional.items() if value is not None}
    try:
        message = _client(s.api_key, s.base_url, float(timeout)).messages.create(**request)
    except anthropic.AnthropicError as e:
        _cool_off.record(reached=not _unreachable(e))
        raise LLMError(str(e)) from e
    _cool_off.record(reached=True)
    return message


def text(message) -> str:
    """The message's text blocks, joined (a local model's thinking block is left out)."""
    return "".join(b.text for b in _blocks(message) if getattr(b, "type", None) == "text")


def tool_input(message, name: str) -> dict | None:
    """The input of the first tool_use block called `name`, or None."""
    return next((b.input for b in _blocks(message) if getattr(b, "type", None) == "tool_use" and b.name == name), None)


@functools.lru_cache(maxsize=8)
def _client(api_key: str, base_url: str, timeout: float) -> anthropic.Anthropic:
    """One SDK client per setting, reused (it keeps its connections open)."""
    return anthropic.Anthropic(
        api_key=api_key,
        base_url=base_url,
        timeout=anthropic.Timeout(timeout, connect=CONNECT_TIMEOUT),
        max_retries=MAX_RETRIES,
    )


def _unreachable(e: anthropic.AnthropicError) -> bool:
    """The server is off, unreachable, too slow or failing (5xx), not refusing a bad request."""
    return isinstance(e, anthropic.APIConnectionError) or (isinstance(e, anthropic.APIStatusError) and e.status_code >= 500)


def _blocks(message) -> list:
    return getattr(message, "content", None) or []
