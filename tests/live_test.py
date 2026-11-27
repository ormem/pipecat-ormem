import asyncio
import json
import os
import time

import aiohttp

from pipecat.frames.frames import LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.tests.utils import run_test

from ormem_pipecat import OrmemMemoryService

BASE = os.environ.get("ORMEM_URL", "https://app.ormem.app")
KEY = os.environ["ORMEM_API_KEY"]
OWNER = f"pipecat-ormem-test-{int(time.time())}"
H = {"Authorization": f"Bearer {KEY}"}


async def main():
    async with aiohttp.ClientSession(trust_env=True) as s:
        async with s.get(f"{BASE}/v1/key", headers=H) as r:
            print("1. key check:", r.status)
        t = time.monotonic()
        async with s.post(f"{BASE}/v1/memories", headers=H, json={"owner": OWNER, "memories": [
            {"body": "I parked the car on level two, spot B14.", "speaker": "Tester", "idempotency_key": f"{OWNER}-1"},
            {"body": "My sister Priya's birthday is on June fifth.", "speaker": "Tester", "idempotency_key": f"{OWNER}-2"},
            {"body": "No wait, I actually parked on level three, spot C7.", "speaker": "Tester", "idempotency_key": f"{OWNER}-3"},
        ]}) as r:
            print(f"2. store: {r.status} in {time.monotonic()-t:.2f}s ->", await r.text())
        await asyncio.sleep(10)
        times = []
        for i in range(3):
            t = time.monotonic()
            async with s.post(f"{BASE}/v1/context", headers=H, json={
                    "owner": OWNER, "question": "Where did I park?", "evidence_budget": 800}) as r:
                body = await r.json(content_type=None)
                times.append(time.monotonic() - t)
                if i == 0:
                    print("3. context status:", r.status)
                    print("   raw response:", json.dumps(body, indent=1)[:3000])
        print("4. /v1/context latency (s):", [round(x, 2) for x in times])

    svc = OrmemMemoryService(api_key=KEY, owner=OWNER, session_id=f"{OWNER}-call", user_name="Tester",
                             base_url=BASE, params=OrmemMemoryService.InputParams(recall_timeout=10))
    ctx = LLMContext(messages=[{"role": "system", "content": "You are helpful."},
                               {"role": "user", "content": "Where did I park?"}])
    await run_test(svc, frames_to_send=[LLMContextFrame(context=ctx)], expected_down_frames=[LLMContextFrame])
    await asyncio.sleep(3)
    mem = [m for m in ctx.get_messages() if str(m.get("content", "")).startswith("[ormem]")]
    print("5. memory message the LLM would see:\n", mem[0]["content"] if mem else "NONE (FAIL)")
    print("RESULT:", "PASS" if mem and "B14" in mem[0]["content"] else "CHECK OUTPUT")


asyncio.run(main())
