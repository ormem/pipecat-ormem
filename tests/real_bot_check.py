"""Real-pipeline check: Ormem memory + Kimi K3 on Bedrock, 3 text turns.

Env: ORMEM_API_KEY, BEDROCK_API_KEY (never printed), BEDROCK_REGION (default us-east-1).
Makes 3 model calls.
"""
import asyncio
import json
import os
import time
from datetime import datetime, timedelta, timezone

import aiohttp

os.environ["AWS_BEARER_TOKEN_BEDROCK"] = os.environ.pop("BEDROCK_API_KEY")

from pipecat.frames.frames import LLMContextFrame, LLMTextFrame, MetricsFrame  # noqa: E402
from pipecat.metrics.metrics import LLMUsageMetricsData  # noqa: E402
from pipecat.pipeline.pipeline import Pipeline  # noqa: E402
from pipecat.pipeline.task import PipelineParams  # noqa: E402
from pipecat.processors.aggregators.llm_context import LLMContext  # noqa: E402
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor  # noqa: E402
from pipecat.services.aws.llm import AWSBedrockLLMService  # noqa: E402
from pipecat.tests.utils import run_test  # noqa: E402

from ormem_pipecat import OrmemMemoryService  # noqa: E402

BASE = os.environ.get("ORMEM_URL", "https://app.ormem.app")
KEY = os.environ["ORMEM_API_KEY"]
REGION = os.environ.get("BEDROCK_REGION", "us-east-1")
MODEL = "us.moonshotai.kimi-k3"
OWNER = f"ormem-botcheck-{int(time.time())}"
H = {"Authorization": f"Bearer {KEY}"}
SYSTEM = "You are a friendly voice assistant. Keep answers short: one or two sentences."
WAIT, NOTES_MAX_WAIT = 120, 900

SESSIONS = [  # (days ago, memories)
    (14, ["I parked on level two, spot B14.", "My meeting with Arjun is at eleven on Friday.",
          "My sister Priya's birthday is on June fifth.", "I keep the spare car key in my desk drawer."]),
    (8, ["Kunal parked on level four, spot D2, when he visited.", "My dentist is Doctor Kulkarni.",
         "Last month at the mall I parked on level one, spot A3.", "Arjun's birthday is on November third."]),
    (2, ["Actually I moved the car to level three, spot C7.", "Arjun moved our meeting to twelve.",
         "I want to visit Japan next April.", "Dad drives a Honda City."]),
]
TURNS = [
    ("Where did I park?", "level three, spot C7", ["c7", "level three", "level 3"]),
    ("When is my meeting with Arjun?", "twelve", ["twelve", "12"]),
    ("And who parked on level four?", "Kunal", ["kunal"]),
]


async def store_and_wait(s):
    now = datetime.now(timezone.utc).replace(microsecond=0)
    items = []
    for n, (days, bodies) in enumerate(SESSIONS):
        for i, b in enumerate(bodies):
            t = now - timedelta(days=days) + timedelta(minutes=3 * i)
            items.append({"body": b, "speaker": "Suyog", "happened_at": t.isoformat(),
                          "session_id": f"{OWNER}-s{n}", "idempotency_key": f"{OWNER}-{n}-{i}"})
    async with s.post(f"{BASE}/v1/memories", headers=H, json={"owner": OWNER, "memories": items}) as r:
        print(f"stored: {r.status} {(await r.json(content_type=None)).get('stored')} memories")
    t0 = time.monotonic()
    await asyncio.sleep(WAIT)
    counts = []
    while True:
        async with s.post(f"{BASE}/v1/context", headers=H,
                          json={"owner": OWNER, "question": "What do you know about me?"}) as r:
            n = len(((await r.json(content_type=None)).get("evidence") or {}).get("notes") or [])
        counts.append(n)
        waited = round(time.monotonic() - t0)
        print(f"  probe after {waited}s: {n} notes")
        if n and len(counts) >= 3 and counts[-1] == counts[-2] == counts[-3]:
            break
        if waited >= NOTES_MAX_WAIT:
            print(f"  WARNING: notes not settled after {waited}s")
            break
        await asyncio.sleep(20)


class Spy(FrameProcessor):
    """Records when the context reaches the LLM and what the Bedrock request looks like."""

    def __init__(self, llm):
        super().__init__()
        self.llm, self.at, self.request = llm, None, None

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame) and direction == FrameDirection.DOWNSTREAM:
            self.at = time.monotonic()
            self.request = await self.llm.get_llm_adapter().get_llm_invocation_params(
                frame.context, system_instruction=None)
        await self.push_frame(frame, direction)


class Collector(FrameProcessor):
    def __init__(self):
        super().__init__()
        self.text, self.first, self.usage = [], None, []

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMTextFrame):
            self.first = self.first or time.monotonic()
            self.text.append(frame.text)
        elif isinstance(frame, MetricsFrame):
            self.usage += [d.value for d in frame.data if isinstance(d, LLMUsageMetricsData)]
        await self.push_frame(frame, direction)


def show_request(req):
    out = []
    if req.get("system"):
        out.append(f"system: {req['system'][0]['text'][:60]!r}")
    for m in req["messages"]:
        parts = [c.get("text", "") for c in m["content"]] if isinstance(m["content"], list) else [m["content"]]
        out.append(f"{m['role']}: " + " | ".join(
            (p[:70] + "…" if len(p) > 70 else p).replace("\n", " ") for p in parts))
    return out


async def main():
    async with aiohttp.ClientSession(trust_env=True) as s:
        await store_and_wait(s)

    memory = OrmemMemoryService(api_key=KEY, owner=OWNER, session_id="botcheck-call-1", user_name="Suyog")
    llm = AWSBedrockLLMService(settings=AWSBedrockLLMService.Settings(model=MODEL), aws_region=REGION)
    ctx = LLMContext(messages=[{"role": "system", "content": SYSTEM}])
    rows = []
    for q, expect, ok_words in TURNS:
        ctx.add_message({"role": "user", "content": q})
        spy, col = Spy(llm), Collector()
        t0 = time.monotonic()
        await run_test(Pipeline([memory, spy, llm, col]), frames_to_send=[LLMContextFrame(context=ctx)],
                       pipeline_params=PipelineParams(enable_metrics=True, enable_usage_metrics=True))
        answer = "".join(col.text).strip()
        roles = [m.get("role") + ("[ormem]" if str(m.get("content", "")).startswith("[ormem]") else "")
                 for m in ctx.get_messages()]
        rows.append({"q": q, "expect": expect, "answer": answer,
                     "right": any(w in answer.lower() for w in ok_words),
                     "lookup_s": round(spy.at - t0, 2) if spy.at else None,
                     "first_text_s": round(col.first - spy.at, 2) if col.first and spy.at else None,
                     "roles": roles, "request": show_request(spy.request) if spy.request else None,
                     "usage": [{"in": u.prompt_tokens, "out": u.completion_tokens} for u in col.usage]})
        ctx.add_message({"role": "assistant", "content": answer})

    await asyncio.sleep(5)
    async with aiohttp.ClientSession(trust_env=True) as s:
        async with s.post(f"{BASE}/v1/context", headers=H,
                          json={"owner": OWNER, "question": "Who parked on level four?"}) as r:
            body = await r.json(content_type=None)
    texts = [i.get("text", "") for i in (body.get("evidence") or {}).get("raw_memories") or []]
    saved = [t for t in texts if t in {q for q, _, _ in TURNS} or any(t == r["answer"] for r in rows)]

    print("\n| Turn | Question | Expected | Bot's answer | Right? | Memory lookup | First text after lookup |")
    print("|---|---|---|---|---|---|---|")
    for i, r in enumerate(rows, 1):
        print(f"| {i} | {r['q']} | {r['expect']} | {r['answer'].replace('|', '/')} | "
              f"{'yes' if r['right'] else 'NO'} | {r['lookup_s']}s | {r['first_text_s']}s |")
    for i, r in enumerate(rows, 1):
        print(f"\nTurn {i} context roles: {r['roles']}")
        print("Bedrock request:")
        for line in r["request"] or []:
            print("   ", line)
        print("usage:", r["usage"])
    print(f"\nModel calls: {len(rows)}; tokens: {sum(u['in'] for r in rows for u in r['usage'])} in, "
          f"{sum(u['out'] for r in rows for u in r['usage'])} out")
    print(f"Call messages saved and found by a later lookup: {len(saved)} -> {saved}")
    with open("local-results/real_bot_check.json", "w") as f:
        json.dump({"owner": OWNER, "rows": rows, "final_lookup": body}, f, indent=1, default=str)


asyncio.run(main())
