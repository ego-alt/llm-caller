# llm-caller

The home stack's LLM client. Library, tapes and situation's tools call the model
through it, so changing the model is an `.env` edit. The model is qwen on the
Mac mini's [Splash](https://github.com/incoai/splash) server, through its
Anthropic-compatible `/v1/messages`.

## Settings

| Variable | Value |
|---|---|
| `LLM_BASE_URL` | The model server: `http://100.121.233.21:8000` (the mini, over Tailscale) |
| `LLM_API_KEY` | Its key (on the mini: `~/splash/api-key`) |
| `LLM_MODEL` | The model it serves, e.g. `qwen4-35b-a3b` |

All three are required. Without them `enabled()` is false and every call raises
`LLMError`; there is no default server.

## API

| Function | Returns |
|---|---|
| `complete(messages=..., system=, max_tokens=1000, temperature=, tools=, tool_choice=, model=, timeout=)` | One answer, whole: the SDK's `Message` |
| `stream(messages=..., system=, max_tokens=1000, temperature=, model=, timeout=)` | The answer's text in pieces, as it's written; closing the generator ends the request |
| `tool_input(message, name)` | The input of the tool call `name`, or `None` |
| `enabled()` | Whether the three settings are set |
| `available()` | Whether it's enabled and not cooling off (below) |
| `settings()` | The three settings |

Arguments left as `None` aren't sent, so the server's defaults apply. `model`
overrides `LLM_MODEL` for one call. Every failure raises `LLMError`; when the
server gave no answer (off, timed out, 5xx, cooling off) it's `Unreachable`, a
kind of `LLMError` worth trying again later.

```python
import llm_caller

if llm_caller.enabled():
    for piece in llm_caller.stream(messages=[{"role": "user", "content": "Tell me about tides"}]):
        print(piece, end="")
```

## Speech

`llm_caller.speech` calls the mini's [Speech](~/speech) server, OpenAI's audio API on
port 8001, with only the standard library.

| Variable | Value |
|---|---|
| `SPEECH_BASE_URL` | `http://100.121.233.21:8001` |
| `SPEECH_API_KEY` | Splash's key; `LLM_API_KEY` is used when it isn't set |

| Function | Returns |
|---|---|
| `speech.transcribe(audio, filename="audio.wav", timeout=300)` | The words in a recording (WAV, m4a, mp3...) |
| `speech.speak(text, voice="", format="wav", timeout=300)` | The text read out, as WAV or `mp4` (Opus) |
| `speech.enabled()` | Whether the URL and a key are set |

Failures are `LLMError`s as above; `Unreachable` when it's off, in lab mode or failing.

## Failures

- **Timeouts:** 5 seconds to connect; 60 seconds for an answer, or between a
  stream's pieces (`timeout=` changes it). Nothing is retried.
- **Cool-off:** after 3 calls in a row that don't reach the server (it's off,
  times out, or answers 5xx), calls fail at once for 5 minutes. A 4xx doesn't
  count: the server answered.

## Reporting

Where `APPLICATION_ROOT` and `INTERNAL_AUTH_SECRET` are set (the home stack's
containers), each answered call's tokens go to the dashboard, for Monitor →
Models. It happens in the background; if the dashboard is off, the call isn't
counted there and nothing else changes.

## Install

```toml
dependencies = ["llm-caller @ git+https://github.com/ego-alt/llm-caller@main"]
```

An app's `uv.lock` pins the commit; `uv lock --upgrade-package llm-caller` takes
a newer one. Docker images need `git` for `uv sync` to fetch it. The Anthropic
SDK is pinned below 1.0, which dropped `temperature`.

## Development

```sh
uv run pytest      # offline: the SDK client is faked
```
