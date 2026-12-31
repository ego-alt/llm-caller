# llm-caller

The home stack's model client. Library, Tapes and Situation's tools call the model through it, so changing the model is an `.env` edit. The model is Qwen on the Mac mini's Splash server, through its Anthropic-compatible `/v1/messages`.

| Variable | Value |
|---|---|
| `LLM_BASE_URL` | `http://100.121.233.21:8000` (the mini, over Tailscale) |
| `LLM_API_KEY` | `~/splash/api-key` on the mini |
| `LLM_MODEL` | e.g. `qwen4-35b-a3b` |

All three are required; there is no default server.

## API

| Function | Returns |
|---|---|
| `complete(messages=..., system=, max_tokens=1000, temperature=, tools=, tool_choice=, model=, timeout=)` | The SDK's `Message` |
| `stream(messages=..., system=, max_tokens=1000, temperature=, model=, timeout=)` | The text in pieces; closing the generator ends the request |
| `tool_input(message, name)` | The input of tool call `name`, or `None` |
| `enabled()`, `available()`, `settings()` | Whether it's set; whether it's set and not cooling off; the three settings |

Arguments left as `None` aren't sent. Every failure raises `LLMError`; `Unreachable` (off, timed out, 5xx, cooling off) is the kind worth retrying later. Timeouts are 5 s to connect and 60 s for an answer or between stream pieces; nothing is retried. After 3 unreachable calls in a row, calls fail at once for 5 minutes.

Where `APPLICATION_ROOT` is set, each call names the app in `X-Home-App`, which Splash's meter counts for Monitor → Models.

## Speech

`llm_caller.speech` calls the mini's Speech server (port 8001) with only the standard library: `transcribe(audio, filename="audio.wav", timeout=300)` gives the words, `speak(text, voice="", format="wav", timeout=300)` the audio (WAV or `mp4`), `enabled()` whether it's set. Settings: `SPEECH_BASE_URL` (`http://100.121.233.21:8001`) and `SPEECH_API_KEY` (falls back to `LLM_API_KEY`).

## Install

```toml
dependencies = ["llm-caller @ git+https://github.com/ego-alt/llm-caller@main"]
```

`uv lock --upgrade-package llm-caller` takes a newer commit. Docker images need `git` for `uv sync`. The Anthropic SDK is pinned below 1.0, which dropped `temperature`. Tests: `uv run pytest` (offline).
