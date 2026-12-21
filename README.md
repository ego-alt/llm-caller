# llm-caller

One configured LLM client for the home stack's apps (library, tapes,
situation's tools), so pointing them at a different model is an `.env` edit,
not a code change. Today that's qwen on the Mac mini's
[Splash](https://github.com/incoai/splash) server.

Everything is configured by environment, and calls are on only when all three
are set (`enabled()`):

| Variable | Does |
|---|---|
| `LLM_BASE_URL` | The model server: the mini, `http://100.121.233.21:8000` over Tailscale |
| `LLM_API_KEY` | The key it takes (Splash's is in `~/splash/api-key` on the mini) |
| `LLM_MODEL` | The model id it serves, e.g. `qwen4-35b-a3b` |

There's no default server, so nothing is sent anywhere you didn't name.
Splash serves Anthropic's Messages API (`/v1/messages`, streamed or not), so the
client is the Anthropic SDK, pinned to the 0.x line (`anthropic>=0.45.2,<1`):
SDK 1.x and later dropped `temperature`.

## When the server is off or busy

The mini can be asleep, off or busy, and nobody should wait on it for long:

- Each call waits at most a minute for its answer (`TIMEOUT`), or, streamed,
  for its next words, and 5 seconds to reach the server at all. Nothing is
  retried. A caller passes `timeout=` for longer or shorter.
- After 3 calls in a row that don't reach the server (it's off, too slow, or
  answers with a 5xx), calls fail at once for 5 minutes, then it's tried again.
  `available()` is false meanwhile, so a batch can stop instead of failing
  track by track. A bad request (a 4xx) doesn't count.

Any failure is an `LLMError`; apps turn it into a friendly error or a
deterministic fallback.

## Use

```python
import llm_caller

if llm_caller.enabled():
    message = llm_caller.complete(
        system="You are concise.",
        messages=[{"role": "user", "content": "Say OK"}],
    )
    print(llm_caller.text(message))

    for piece in llm_caller.stream(messages=[{"role": "user", "content": "Tell me about tides"}]):
        print(piece, end="", flush=True)
```

- `complete()` returns the whole answer; `stream()` yields its text as the
  model writes it, and closing the generator early ends the request. Both
  send only what they're given (the server's defaults apply to the rest), and
  `model=` picks a model other than `LLM_MODEL`.
- `text(message)` joins a whole answer's text blocks; for structured output,
  pass `tools`/`tool_choice` to `complete()` and read the answer with
  `tool_input(message, "name")`.
- `enabled()`: the three settings are there. `available()`: and the server
  isn't being left alone. `settings()`: what the environment says.

## Try it

```sh
LLM_BASE_URL=http://100.121.233.21:8000 \
LLM_API_KEY="$(cat ~/splash/api-key)" \
LLM_MODEL=qwen4-35b-a3b \
  uv run python -c 'import llm_caller; print(llm_caller.text(llm_caller.complete(messages=[{"role":"user","content":"Reply with exactly: OK"}], max_tokens=100)))'
```

## Consume it

```toml
dependencies = ["llm-caller @ git+https://github.com/ego-alt/llm-caller@main"]
```

The app's `uv.lock` pins the commit, so a change here reaches an app only when
it runs `uv lock --upgrade-package llm-caller`. Its Docker image needs `git`
for `uv sync` to fetch it.

Tests: `uv run pytest`. No network: the SDK client is faked.
