# llm-caller

One configured LLM client for the home stack's apps — library, tapes,
situation — so pointing them at a different model is an `.env` edit, not a
code change.

Everything is configured by environment:

| Variable | Does |
|---|---|
| `ANTHROPIC_API_KEY` | The feature switch: any value turns calls on (the local Splash server's key lives in `~/splash/api-key` on the mini) |
| `ANTHROPIC_BASE_URL` | Where calls go. Default `https://api.anthropic.com`; on the home stack, the mini's Splash server, e.g. `http://100.121.233.21:8000` over tailscale |
| `LLM_MODEL` | The model id the endpoint serves, e.g. `qwen4-35b-a3b` |

The Anthropic SDK speaks both ends: Splash serves an Anthropic-compatible
`/v1/messages`, so the same code runs against the local server and Anthropic
cloud. Calls are sequential — no Batches API — so both behave the same.

The SDK is pinned to the 0.x line (`anthropic>=0.45.2,<1`): that's the wire
format Splash serves and every home-stack app is built against (SDK 1.x and
2.x dropped `temperature` and reshaped the request).

## Use

```python
import llm_caller

message = llm_caller.complete(
    system="You are concise.",
    messages=[{"role": "user", "content": "Say OK"}],
)
print(message.content[0].text)
```

For structured output, pass `tools`/`tool_choice` and pull the answer out with
`llm_caller.tool_input(message, "name")`. Check `llm_caller.enabled()` before
offering a feature; `llm_caller.client()` raises `LLMError` (its message
contains `ANTHROPIC_API_KEY`) when the feature isn't configured — apps turn
that into a friendly error or a deterministic fallback.

## Try it

```sh
ANTHROPIC_API_KEY="$(cat ~/splash/api-key)" \
ANTHROPIC_BASE_URL=http://100.121.233.21:8000 \
LLM_MODEL=qwen4-35b-a3b \
  uv run python -c 'import llm_caller; print(llm_caller.complete(system="You are concise.", messages=[{"role":"user","content":"Reply with exactly: OK"}], max_tokens=100).content[0].text)'
```

## Consume it

```toml
dependencies = ["llm-caller @ git+https://github.com/ego-alt/llm-caller@main"]
```

Tests: `uv run pytest` — no network, the SDK is faked.