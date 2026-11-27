""""Answer right" step: give each saved /v1/context reply (whole, including
`instructions`) plus the bot's normal prompt to Kimi K3 on Amazon Bedrock, and
check that the answer gives the newer value. Makes model calls.

Env:
  BEDROCK_API_KEY   Bedrock API key (bearer). Never printed.
  BEDROCK_REGION    default us-east-1
  ANSWER_MODEL      default us.moonshotai.kimi-k3
  BOT_PROMPT_FILE   optional: file with the bot's normal system prompt
  SCOPE             corrections (default, 4 calls per file) or all

Run: python tests/eval_answer.py eval_scale_60_settled.json eval_scale_120_settled.json
"""

import asyncio
import json
import os
import re
import sys
from urllib.parse import quote

import aiohttp

KEY = os.environ["BEDROCK_API_KEY"]
REGION = os.environ.get("BEDROCK_REGION", "us-east-1")
MODEL = os.environ.get("ANSWER_MODEL", "us.moonshotai.kimi-k3")
SCOPE = os.environ.get("SCOPE", "corrections")
URL = f"https://bedrock-runtime.{REGION}.amazonaws.com/model/{quote(MODEL, safe='')}/converse"

DEFAULT_BOT_PROMPT = ("You are a friendly voice assistant. Keep answers short and "
                      "conversational: one or two sentences.")
_pf = os.environ.get("BOT_PROMPT_FILE")
BOT_PROMPT = open(_pf).read().strip() if _pf else DEFAULT_BOT_PROMPT

# (patterns for the newer value, patterns for the outdated value)
CHECKS = {
    "When is my meeting with Arjun?": ([r"\btwelve\b", r"\b12\b", r"\bnoon\b"], [r"\beleven\b", r"\b11\b"]),
    "Who has my drill?": ([r"\bgot it back\b", r"\byou have\b", r"\breturned\b", r"\bback\b"],
                          [r"\bShah has\b", r"\bwith Mr\.? Shah\b", r"\bMr\.? Shah still\b"]),
    "Where did I park?": ([r"\bC ?7\b", r"level three", r"level 3"], [r"\bB ?14\b", r"level two", r"level 2"]),
    "When is Grandma's eye check-up?": ([r"twenty-fifth", r"\b25(th)?\b"], [r"twenty-second", r"\b22(nd)?\b"]),
}


def system_prompt(body):
    return (f"{BOT_PROMPT}\n\nWhat you remember about this user (Ormem lookup reply, JSON):\n"
            f"{json.dumps(body, ensure_ascii=False)}")


async def answer(s, q, body):
    payload = {
        "system": [{"text": system_prompt(body)}],
        "messages": [{"role": "user", "content": [{"text": q}]}],
        "inferenceConfig": {"temperature": 0, "maxTokens": 2000},
    }
    async with s.post(URL, json=payload, headers={"Authorization": f"Bearer {KEY}"}) as r:
        data = await r.json(content_type=None)
        if r.status >= 300:
            msg = json.dumps(data)[:500].replace(KEY, "<key>")
            raise SystemExit(f"model call failed: {r.status} {msg}")
    blocks = ((data.get("output") or {}).get("message") or {}).get("content") or []
    text = " ".join(b["text"] for b in blocks if isinstance(b, dict) and "text" in b).strip()
    return text, data.get("usage") or {}


def judge(q, text):
    new, old = CHECKS[q]
    ok_new = any(re.search(p, text, re.I) for p in new)
    has_old = any(re.search(p, text, re.I) for p in old)
    return ok_new, has_old


async def main():
    tok_in = tok_out = calls = 0
    print(f"Model {MODEL} on Bedrock ({REGION}); bot prompt: "
          f"{'from ' + _pf if _pf else 'default voice-assistant prompt'}")
    async with aiohttp.ClientSession(trust_env=True) as s:
        for path in sys.argv[1:]:
            run = json.load(open(path))
            rows = run["corrections"] + (run["results"] if SCOPE == "all" else [])
            print(f"\n=== {path} (RUN {run['run']}) ===")
            print("| Question | Expected (newer) | Outdated | Model's answer | Answer right | Also mentions outdated |")
            print("|---|---|---|---|---|---|")
            right = n = 0
            for r in rows:
                text, usage = await answer(s, r["q"], r["body"])
                calls += 1
                tok_in += usage.get("inputTokens", 0)
                tok_out += usage.get("outputTokens", 0)
                if r["q"] not in CHECKS:
                    print(f"| {r['q']} | | | {text} | (not scored) | |")
                    continue
                ok, has_old = judge(r["q"], text)
                n += 1
                right += ok
                print(f"| {r['q']} | {r.get('expect', '')} | {r.get('outdated', '')} | "
                      f"{text.replace('|', '/')} | {'yes' if ok else 'NO'} | {'yes' if has_old else 'no'} |")
            print(f"Answer right: {right}/{n}")
    print(f"\n{calls} calls; tokens used: {tok_in} in, {tok_out} out")


asyncio.run(main())
