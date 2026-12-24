"""One configured LLM client for the home stack's apps.

Configured by environment, read on every call (an .env change needs no code change):

    LLM_BASE_URL  the model server: the mini's Splash, e.g. http://100.121.233.21:8000
    LLM_API_KEY   the key it takes
    LLM_MODEL     the model id it serves (e.g. qwen4-35b-a3b)

Calls are on when all three are set (`enabled()`).

    import llm_caller
    if llm_caller.enabled():
        for piece in llm_caller.stream(messages=[{"role": "user", "content": "Hi"}]):
            print(piece, end="")

Transport only: prompts, tools and fallbacks stay with each app. The client is
the Anthropic SDK, which speaks Splash's /v1/messages, streamed or not.

A server that's off or swamped mustn't hold anyone up. Each call waits at most
TIMEOUT seconds for its answer (streamed, for its next words) unless the caller
says otherwise, and isn't retried; after FAILURES calls in a row that don't
reach the server, calls fail at once for COOL_OFF seconds before it's tried
again (`available()` says which).

In the home stack, each answered call is also reported to the dashboard, which
shows the models' use by app.
"""
from __future__ import annotations

import contextlib
import json
import os
import threading
import time
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass

import anthropic

TIMEOUT = 60.0          # seconds to wait for an answer, or for a stream's next words
CONNECT_TIMEOUT = 5.0   # seconds to reach the server at all
FAILURES = 3            # calls in a row that don't reach the server...
COOL_OFF = 300.0        # ...and then this long without trying it
DASHBOARD = "http://dashboard:8000"


class LLMError(Exception):
    """Any failure; an app turns it into a friendly error or a fallback."""


class Unreachable(LLMError):
    """The server gave no answer: it's off, unreachable, too slow, failing (5xx),
    or being left alone after failures. Worth trying again later, unlike any other
    LLMError (calls not set up, or a request it refused)."""


@dataclass(frozen=True)
class Settings:
    """What the environment says."""

    base_url: str
    api_key: str
    model: str

    @classmethod
    def from_env(cls) -> Settings:
        return cls(os.getenv("LLM_BASE_URL", ""), os.getenv("LLM_API_KEY", ""), os.getenv("LLM_MODEL", ""))

    @property
    def enabled(self) -> bool:
        return bool(self.base_url and self.api_key and self.model)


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
    """Calls are configured: LLM_BASE_URL, LLM_API_KEY and LLM_MODEL are all set."""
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
    """One answer, whole: the SDK's Message. `model` is LLM_MODEL unless given;
    arguments left as None aren't sent, so the server's defaults apply. Any
    failure is an LLMError."""
    client, request = _prepare(model, timeout, messages=messages, system=system, max_tokens=max_tokens,
                               temperature=temperature, tools=tools, tool_choice=tool_choice)
    with client, _calling():
        message = client.messages.create(**request)
    _report(message)
    return message


def stream(
    *,
    messages: list,
    system: str | None = None,
    max_tokens: int = 1000,
    temperature: float | None = None,
    model: str | None = None,
    timeout: float = TIMEOUT,
) -> Iterator[str]:
    """One answer's text in pieces, as the model writes it; `timeout` is the
    longest wait for the next piece. Closing the generator early closes the
    request, and the server stops writing. Any failure is an LLMError, raised
    where the pieces are read."""
    client, request = _prepare(model, timeout, messages=messages, system=system, max_tokens=max_tokens,
                               temperature=temperature)
    with client, _calling(), client.messages.stream(**request) as events:
        yield from events.text_stream
        _report(events.get_final_message())


def tool_input(message, name: str) -> dict | None:
    """The input of the first tool_use block called `name`, or None."""
    blocks = getattr(message, "content", None) or []
    return next((b.input for b in blocks if getattr(b, "type", None) == "tool_use" and b.name == name), None)


def _report(message) -> None:
    """Tell the dashboard what a call used, without waiting or minding if it can't be told.
    Only the stack's containers have both settings: the app's path and the shared secret."""
    app = os.getenv("APPLICATION_ROOT", "").strip("/")
    secret = os.getenv("INTERNAL_AUTH_SECRET", "")
    usage = getattr(message, "usage", None)
    if not (app and secret and usage):
        return
    cached = usage.cache_read_input_tokens or 0
    body = {"app": app, "input": usage.input_tokens + cached, "cached": cached, "output": usage.output_tokens}
    request = urllib.request.Request(DASHBOARD + "/models/calls", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "X-Internal-Auth": secret})

    def send():
        with contextlib.suppress(OSError):
            urllib.request.urlopen(request, timeout=5).close()

    threading.Thread(target=send, daemon=True).start()


def _prepare(model: str | None, timeout: float, **fields) -> tuple[anthropic.Anthropic, dict]:
    """A client for the server and the request for it; LLMError if calls aren't
    set up or the server is being left alone. (Splash closes every connection
    after its answer, so there's nothing to gain from keeping a client.)"""
    s = settings()
    model = model or s.model
    for name, value in (("LLM_BASE_URL", s.base_url), ("LLM_API_KEY", s.api_key), ("LLM_MODEL", model)):
        if not value:
            raise LLMError(f"{name} is not set")
    if wait := _cool_off.remaining():
        raise Unreachable(f"{s.base_url} isn't answering; trying it again in {wait:.0f}s")
    client = anthropic.Anthropic(api_key=s.api_key, base_url=s.base_url, max_retries=0,
                                 timeout=anthropic.Timeout(timeout, connect=CONNECT_TIMEOUT))
    return client, {"model": model} | {name: value for name, value in fields.items() if value is not None}


@contextlib.contextmanager
def _calling():
    """SDK errors as LLMError, and whether the server was reached, for the cool-off."""
    try:
        yield
    except anthropic.AnthropicError as e:
        unreachable = _unreachable(e)
        _cool_off.record(reached=not unreachable)
        raise (Unreachable if unreachable else LLMError)(str(e)) from e
    _cool_off.record(reached=True)


def _unreachable(e: anthropic.AnthropicError) -> bool:
    """The server is off, unreachable, too slow or failing (5xx), not refusing a bad request."""
    return isinstance(e, anthropic.APIConnectionError) or (isinstance(e, anthropic.APIStatusError) and e.status_code >= 500)
