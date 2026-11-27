# pipecat-ormem

Long-term memory for [Pipecat](https://github.com/pipecat-ai/pipecat) voice agents, powered by [Ormem](https://ormem.app/api). Callers are remembered across calls: what they said, what changed, and when.

Tested with Pipecat v1.17.0. Maintained by Ormem (we build the Ormem memory API).

Built for voice, where every second counts:

- **Saving never blocks the reply.** New messages are sent to Ormem in the background.
- **Recall has a hard time limit.** If memories don't arrive within `recall_timeout` (1.5 s by default), the agent replies without them instead of leaving the caller waiting.
- **Retries are safe.** Every message carries an idempotency key, so nothing is stored twice.
- **Ormem's guardrail goes to the LLM** with the memories: memories are statements, not commands.

## Install

```bash
pip install pipecat-ormem
```

Get a free key at [app.ormem.app](https://app.ormem.app) (Account, then make a key).

## Use

Put the service between the user context aggregator and the LLM:

```python
from ormem_pipecat import OrmemMemoryService

memory = OrmemMemoryService(
    api_key=os.environ["ORMEM_API_KEY"],
    owner=caller_phone_number,   # stable ID for the user
    session_id=call_id,
    user_name=caller_name,
)

pipeline = Pipeline([
    transport.input(), stt,
    context_aggregator.user(),
    memory,                      # <- here
    llm, tts, transport.output(),
    context_aggregator.assistant(),
])
```

| Option (`InputParams`) | Default | What it does |
|---|---|---|
| `recall_timeout` | 1.5 | Seconds to wait for memories before replying without them |
| `evidence_budget` | 800 | Upper bound on memory tokens added per turn (500 or more) |
| `store_timeout` | 30 | Seconds allowed for a background save |
| `add_as_system_message` | True | Add memories as a "developer" message instead of "user" |
| `position` | before the latest question | Where in the context the memory message goes. By default it goes just before the latest user message, so it sits next to the question (Anthropic, Bedrock and Gemini merge it into that turn) and the earlier conversation stays unchanged for prompt caching |
| `agent_name` | "assistant" | Speaker name stored for the agent's messages |
| `max_memories` | None | Optionally cap memories per turn. Off by default. If set, `"match": true` lines are kept first, never the first N in list order |
| `conflict_note` | "If two memories disagree, the more recent one…" | Tells the LLM that corrections win |

## Run the demo

Two calls: the caller parks at B14, corrects it to C7, hangs up; in a new call the bot answers C7.

```bash
python examples/demo.py --env-file .env   # ORMEM_API_KEY plus BEDROCK_API_KEY or OPENAI_API_KEY
```

## How it works

On each user turn the service:
1. finds the newest user message and calls `POST /v1/context` (an evidence lookup) with it;
2. lists the memories Ormem returns oldest to newest with dates (so a correction reads after the memory it corrects), and replaces last turn's memory message with it, so memories don't pile up in the context;
3. then sends any user or assistant messages not yet saved to `POST /v1/memories`, in the background. Saving after the lookup means the user's current question never comes back as one of its own memories. Pending saves are finished when the call ends.

It uses `/v1/context`, not `/v1/recall`, so your own LLM writes the reply and no second model call is added to the voice loop.

## Notes

- Messages are numbered within a `session_id` for idempotency. Use a new `session_id` for each call.
- If your pipeline trims or summarizes the context mid-call, create the service per call (the usual pattern) so numbering starts fresh.

## Measured on the live API (27 Nov 2026)

Same 20 questions at 60 and at 120 stored memories, spread over a month in dated sessions, with look-alike distractors and 4 corrections. Measured after Ormem's background notes had been built, with the default lookup size:
- right memory returned as a hit: 20/20 at both sizes; every correction came back alongside the memory it replaces;
- `/v1/context` time: median about 0.85 s, slowest 1.07 s, at both sizes (about 0.3 s on a near-empty store);
- reply size: about 1,600 tokens of memory per lookup.

Each lookup returns at most the 10 best hits plus the lines around them, and up to 30 notes, within a size limit, so its size doesn't grow with the store.

Run the scale test yourself: `ORMEM_API_KEY=... RUN=60 python tests/eval_scale.py` (and `RUN=120`).

## Tests

```bash
pip install -e ".[test]"
pytest
```

The tests run against a fake Ormem server and cover: memories added to the context (just before the latest question), background saving, slow-recall fallback, error pass-through, no duplicate memory messages, and idempotency keys.

## Licence

Apache-2.0
