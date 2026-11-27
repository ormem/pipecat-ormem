"""Scale test for /v1/context, following Suyog's method (27 Nov 2026).

One variable per run: the number of memories. Same questions, same server,
same wait, same evidence_budget (the server default: not sent) in every run.

  RUN=60   -> 50 everyday memories + 10 look-alikes
  RUN=120  -> the same 60 + 40 more everyday memories + 20 more look-alikes

Every memory has its own happened_at and session_id, spread over 30 days in
sessions of ~5 lines. Each correction is in its own later session, dated
after the memory it corrects.

Scores per question (no "top 3", no "ranked first"):
  found          the right memory's id is in evidence_ids
  hit            that memory has "match": true in raw_memories
  correction     (correction questions) old AND new ids both in evidence_ids
  latency, evidence_tokens

The "answer right" step (sending the reply to an LLM) is separate and off
unless ANSWER_MODEL is set; it costs model calls.

Run: ORMEM_API_KEY=... RUN=60 python tests/eval_scale.py
"""

import asyncio
import json
import os
import statistics
import time
from datetime import datetime, timedelta, timezone

import aiohttp

BASE = os.environ.get("ORMEM_URL", "https://app.ormem.app")
KEY = os.environ["ORMEM_API_KEY"]
RUN = int(os.environ.get("RUN", "60"))
WAIT = int(os.environ.get("ORMEM_EVAL_WAIT", "120"))          # minimum wait after storing
NOTES_MAX_WAIT = int(os.environ.get("ORMEM_NOTES_MAX_WAIT", "900"))  # then poll until notes settle
PROBE = "What do you know about me?"
OWNER = f"ormem-scale-{RUN}-{int(time.time())}"
H = {"Authorization": f"Bearer {KEY}"}
OUT = os.environ.get("EVAL_OUT", f"eval_scale_{RUN}.json")

BASE_MEMORIES = [
    "My sister Priya's birthday is on June fifth.",
    "My mother's name is Sunita.",
    "My dad likes filter coffee, not tea.",
    "My nephew Aarav is seven years old.",
    "Our cousin Rohan lives in Pune.",
    "Priya is allergic to peanuts.",
    "Mom's phone is a Samsung Galaxy A54.",
    "We're having a family dinner at home on Sunday evening.",
    "Grandma's eye check-up is on the twenty-second of this month.",
    "Aarav's school is called Green Valley School.",
    "My car is a Volkswagen Tiguan.",
    "The car is due for service at ten thousand kilometres.",
    "I keep the spare car key in the top drawer of my desk.",
    "The Wi-Fi router is in the living room behind the TV.",
    "My passport is in the blue folder in the cupboard.",
    "I lent my drill to my neighbour Mr. Shah.",
    "My laptop is a MacBook Pro with an M3 chip.",
    "The house insurance renews in March.",
    "I bought new running shoes last week, Asics Novablast.",
    "My bike lock code is four seven one nine.",
    "I need to finish the Closeup Pixels website by Friday.",
    "My meeting with Arjun is tomorrow at eleven in the morning.",
    "The client for Closeup Pixels is called Neha.",
    "Our team standup is every weekday at ten.",
    "I'm presenting the Ormem demo next Thursday.",
    "The invoice for the logo project is fifty thousand rupees.",
    "I still haven't sent the invoice for the logo project.",
    "My manager prefers updates on Slack, not email.",
    "The Orson phone is a Honor 8 Pro.",
    "I want to publish the Orson repo by the end of the month.",
    "I should start running tomorrow morning.",
    "My dentist is Doctor Kulkarni.",
    "I have to call the dentist on Friday at three PM.",
    "I take a vitamin D tablet every Monday.",
    "I want to drink three litres of water a day.",
    "I slept badly last night, only five hours.",
    "My gym membership expires on December thirty-first.",
    "I'm trying to cut down on sugar.",
    "My blood group is B positive.",
    "I did yoga for thirty minutes today.",
    "My favourite restaurant is Bombay Canteen.",
    "I don't like mushrooms.",
    "I want to visit Japan next April.",
    "I have to go to a wedding this weekend in Nashik.",
    "I need to plan the route for the Nashik wedding.",
    "The book I'm reading is Project Hail Mary.",
    "I want to learn to play the guitar this year.",
    "Idea: Orson could remind me about birthdays in the morning.",
    "My favourite movie is Interstellar.",
    "I parked the car on level two, spot B14.",
]
BASE_DISTRACTORS = [
    "Last month at the mall I parked on level one, spot A3.",
    "Dad drives a Honda City.",
    "Rohan's birthday is in October.",
    "My old phone was a Samsung Galaxy S9.",
    "Neha's birthday is on June twentieth.",
    "My friend Kunal's dentist is Doctor Mehta.",
    "I lent my ladder to Mrs. Iyer last year and got it back.",
    "My office Wi-Fi password changed last week.",
    "I watched Inception again yesterday.",
    "The gym near work opens at six.",
]
EXTRA_MEMORIES = [
    "My landlord is Mr. Desai and rent is due on the fifth.",
    "The electricity bill is paid automatically from my HDFC account.",
    "My best friend Kunal is moving to Bangalore in January.",
    "Kunal's wedding is on February fourteenth in Goa.",
    "I'm allergic to penicillin.",
    "My doctor is Doctor Rao at Apollo Clinic.",
    "My eye prescription is minus two in both eyes.",
    "I need to renew my driving licence before March tenth.",
    "My PAN card is in the brown envelope in the study.",
    "The plumber's number is saved as Raju Plumber.",
    "The washing machine warranty ends in August.",
    "I ordered a new office chair from Featherlite; it arrives Tuesday.",
    "My mother's birthday is on September ninth.",
    "Dad's knee surgery is scheduled for January twentieth.",
    "Aarav wants a Lego set for his birthday.",
    "Aarav's birthday is on April second.",
    "Priya's husband is called Vikram.",
    "Vikram works at Infosys in Pune.",
    "We're planning a family trip to Kerala in May.",
    "I want to read Atomic Habits next.",
    "My Netflix subscription renews on the fifteenth.",
    "The Ormem domain renews in October.",
    "My AWS bill last month was eighty dollars.",
    "The Ormem API runs on a Hetzner server in Germany.",
    "I'm talking to Furhat Robotics about a pilot.",
    "Neha wants the Closeup Pixels website in blue and white.",
    "The Closeup Pixels launch is planned for December first.",
    "My co-working space is Bhive in Koramangala.",
    "My UPI PIN hint is my first bike's number.",
    "I'm learning Japanese on Duolingo, day forty.",
    "My guitar teacher is Sameer, lessons on Saturdays at five.",
    "I run five kilometres on Tuesdays and Thursdays.",
    "My resting heart rate is around sixty-two.",
    "I'm vegetarian on Tuesdays.",
    "My favourite dessert is gulab jamun.",
    "I can't stand loud restaurants.",
    "My Wi-Fi password at home is on a sticker under the router.",
    "The spare house key is with our neighbour Mrs. Kulkarni.",
    "My laptop charger is in the grey backpack.",
    "I promised Rohan I'd help him move on Saturday.",
]
EXTRA_DISTRACTORS = [
    "Kunal parked on level four, spot D2, when he visited.",
    "Vikram drives a Hyundai Creta.",
    "Mrs. Kulkarni's birthday is in July.",
    "Doctor Rao's clinic is closed on Sundays.",
    "My old passport was in the red folder before I moved.",
    "Rohan's car is a Maruti Swift.",
    "Last year I was allergic to dust in winter.",
    "The office meeting room is called Everest.",
    "Kunal's dentist appointment was last Friday.",
    "Priya's old phone was an iPhone 11.",
    "I used to keep the car key in the kitchen drawer.",
    "Neha's company used to be called Pixel Point.",
    "Arjun's birthday is on November third.",
    "My cousin in Pune has a dog named Bruno.",
    "Last winter the gym membership was cheaper.",
    "The old router was in the bedroom.",
    "I watched Interstellar's director's new movie last week.",
    "My sister used to live in Mumbai.",
    "Japan was too expensive last year.",
    "I sold my old bike last March.",
]
# (correction, exact text of the memory it corrects). All originals are in
# BASE_MEMORIES, so both runs have the same corrections.
CORRECTIONS = [
    ("No, the meeting with Arjun is at twelve, not eleven.",
     "My meeting with Arjun is tomorrow at eleven in the morning."),
    ("Actually, I got the drill back from Mr. Shah.",
     "I lent my drill to my neighbour Mr. Shah."),
    ("Update: I moved the car, it's now on level three, spot C7.",
     "I parked the car on level two, spot B14."),
    ("Grandma's eye check-up has moved to the twenty-fifth.",
     "Grandma's eye check-up is on the twenty-second of this month."),
]
# Same 20 questions in both runs: (question, exact text of the right memory)
QUESTIONS = [
    ("When is my sister's birthday?", "My sister Priya's birthday is on June fifth."),
    ("What car do I drive?", "My car is a Volkswagen Tiguan."),
    ("Where's the spare car key?", "I keep the spare car key in the top drawer of my desk."),
    ("When do I have to call the dentist?", "I have to call the dentist on Friday at three PM."),
    ("What's the name of my dentist?", "My dentist is Doctor Kulkarni."),
    ("Have I sent the logo invoice?", "I still haven't sent the invoice for the logo project."),
    ("How old is Aarav?", "My nephew Aarav is seven years old."),
    ("Is there anything Priya can't eat?", "Priya is allergic to peanuts."),
    ("What am I doing this weekend?", "I have to go to a wedding this weekend in Nashik."),
    ("When does my gym membership end?", "My gym membership expires on December thirty-first."),
    ("Do I own a Mercedes?", "My car is a Volkswagen Tiguan."),
    ("Where is my passport?", "My passport is in the blue folder in the cupboard."),
    ("How did I sleep last night?", "I slept badly last night, only five hours."),
    ("Which trip am I planning next year?", "I want to visit Japan next April."),
    ("What's my blood group?", "My blood group is B positive."),
    ("What phone does my mom use?", "Mom's phone is a Samsung Galaxy A54."),
    ("Who is the client for Closeup Pixels?", "The client for Closeup Pixels is called Neha."),
    ("What's my favourite movie?", "My favourite movie is Interstellar."),
    ("What's my bike lock code?", "My bike lock code is four seven one nine."),
    ("Where's the Wi-Fi router?", "The Wi-Fi router is in the living room behind the TV."),
]
CORRECTION_QUESTIONS = [
    ("When is my meeting with Arjun?", 0, "twelve", "eleven"),
    ("Who has my drill?", 1, "got it back / you have it", "Mr. Shah has it"),
    ("Where did I park?", 2, "level three, spot C7", "level two, spot B14"),
    ("When is Grandma's eye check-up?", 3, "the twenty-fifth", "the twenty-second"),
]


def _deal(pool, mult):
    """Deterministic shuffle so topics and look-alikes mix across sessions."""
    return [pool[i] for i in sorted(range(len(pool)), key=lambda i: (i * mult) % len(pool))]


def build():
    """Same 60 memories with the same dates in both runs; RUN=120 adds 60 more
    in their own sessions on the days in between."""
    now = datetime.now(timezone.utc).replace(microsecond=0, second=0, minute=0)
    start = now - timedelta(days=30)
    per_session = 5
    items = []

    def place(pool, first_day, every_days, hour, prefix):
        for i, body in enumerate(pool):
            s = i // per_session
            t = start + timedelta(days=first_day + s * every_days, hours=hour,
                                  minutes=3 * (i % per_session))
            items.append({"body": body, "speaker": "Suyog", "happened_at": t.isoformat(),
                          "session_id": f"{prefix}-{s:02d}"})

    # 60 shared memories: 12 sessions, every 2 days from day 1 (days 1..23), 9 AM.
    place(_deal(BASE_MEMORIES + BASE_DISTRACTORS, 37), 1, 2, 9, "conv")
    if RUN >= 120:
        # 60 extra: 12 sessions on the days in between (days 2..24), 7 PM.
        place(_deal(EXTRA_MEMORIES + EXTRA_DISTRACTORS, 23), 2, 2, 19, "conv-x")
    corr = []
    for j, (text, _orig) in enumerate(CORRECTIONS):
        # Days 27 and 28: after every original (latest original is day 24).
        t = start + timedelta(days=27 + j * 0.5, hours=10)
        corr.append({"body": text, "speaker": "Suyog", "happened_at": t.isoformat(),
                     "session_id": f"conv-corr-{j}"})
    return items, corr


async def store(s, memories, tag):
    ids = {}
    for b in range(0, len(memories), 50):
        chunk = memories[b:b + 50]
        for k, m in enumerate(chunk):
            m["idempotency_key"] = f"{OWNER}-{tag}-{b + k}"
        async with s.post(f"{BASE}/v1/memories", headers=H,
                          json={"owner": OWNER, "memories": chunk}) as r:
            body = await r.json(content_type=None)
            if r.status >= 300 or len(body.get("source_ids", [])) != len(chunk):
                raise SystemExit(f"store failed or no ids: {r.status} {body}")
            for m, sid in zip(chunk, body["source_ids"]):
                ids[m["body"]] = sid
    return ids


async def ask(s, q):
    t = time.monotonic()
    async with s.post(f"{BASE}/v1/context", headers=H, json={"owner": OWNER, "question": q}) as r:
        body = await r.json(content_type=None)
        return r.status, body, time.monotonic() - t


def raw_by_id(body):
    out = {}
    for item in (body.get("evidence") or {}).get("raw_memories") or []:
        if isinstance(item, dict) and item.get("id"):
            out[item["id"]] = item
    return out


async def main():
    items, corr = build()
    async with aiohttp.ClientSession(trust_env=True) as s:
        ids = await store(s, items, "m")
        ids.update(await store(s, corr, "c"))
        print(f"RUN={RUN}: stored {len(items)} memories + {len(corr)} corrections; "
              f"waiting {WAIT}s for notes; evidence_budget = server default")
        t0 = time.monotonic()
        await asyncio.sleep(WAIT)
        # Wait until notes appear and their count stops changing for two polls in a row.
        counts = []
        while True:
            _, pb, _ = await ask(s, PROBE)
            n = len((pb.get("evidence") or {}).get("notes") or [])
            counts.append(n)
            waited = round(time.monotonic() - t0)
            print(f"  probe after {waited}s: {n} notes")
            if n and len(counts) >= 3 and counts[-1] == counts[-2] == counts[-3]:
                break
            if waited >= NOTES_MAX_WAIT:
                print(f"  WARNING: notes not settled after {waited}s; scoring anyway")
                break
            await asyncio.sleep(20)
        notes_wait = round(time.monotonic() - t0)

        results, mismatches = [], 0
        text_by_id = {v: k for k, v in ids.items()}
        for q, right in QUESTIONS:
            status, body, dt = await ask(s, q)
            rid = ids[right]
            raws = raw_by_id(body)
            for i, it in raws.items():
                if i in text_by_id and it.get("text") and it["text"] != text_by_id[i]:
                    mismatches += 1
            results.append({
                "q": q, "status": status, "secs": round(dt, 3),
                "tokens": body.get("evidence_tokens"),
                "notes": len((body.get("evidence") or {}).get("notes") or []),
                "found": rid in (body.get("evidence_ids") or []),
                "hit": bool(raws.get(rid, {}).get("match")),
                "returned": len(body.get("evidence_ids") or []),
                "matches": [it.get("text") for it in raws.values() if it.get("match")][:5],
                "body": body,
            })
        corr_results = []
        for q, j, new_value, old_value in CORRECTION_QUESTIONS:
            status, body, dt = await ask(s, q)
            new_id, old_id = ids[CORRECTIONS[j][0]], ids[CORRECTIONS[j][1]]
            ev = body.get("evidence_ids") or []
            raws = raw_by_id(body)
            corr_results.append({
                "q": q, "status": status, "secs": round(dt, 3), "tokens": body.get("evidence_tokens"),
                "old_found": old_id in ev, "new_found": new_id in ev,
                "present": old_id in ev and new_id in ev,
                "new_hit": bool(raws.get(new_id, {}).get("match")),
                "returned": len(ev), "notes": len((body.get("evidence") or {}).get("notes") or []), "expect": new_value, "outdated": old_value,
                "body": body,
            })

    def pct(xs):
        return f"{sum(xs)}/{len(xs)}"

    lat = [r["secs"] for r in results + corr_results]
    toks = [r["tokens"] for r in results + corr_results if isinstance(r["tokens"], (int, float))]
    print(f"\n=== RUN {RUN}: {len(items)} memories + 4 corrections, waited {notes_wait}s until notes settled, default evidence_budget ===")
    print("| Metric | Result |\n|---|---|")
    print(f"| Found (right id in evidence_ids) | {pct([r['found'] for r in results])} |")
    print(f"| Found as a hit (match: true) | {pct([r['hit'] for r in results])} |")
    print(f"| Correction present (old and new both returned) | {pct([r['present'] for r in corr_results])} |")
    print(f"| Correction is a hit | {pct([r['new_hit'] for r in corr_results])} |")
    print("| Answer right | not run (needs model calls) |")
    print(f"| Time per lookup | median {statistics.median(lat):.2f}s, max {max(lat):.2f}s |")
    if toks:
        print(f"| evidence_tokens | median {statistics.median(toks):.0f}, max {max(toks):.0f} |")
    print(f"| Ids in evidence_ids per lookup (lines + notes) | median {statistics.median([r['returned'] for r in results + corr_results])} (store has {len(items) + 4} memories) |")
    print(f"| Notes per lookup | median {statistics.median([r['notes'] for r in results])}, min {min(r['notes'] for r in results)} |")
    if mismatches:
        print(f"WARNING: {mismatches} id/text mismatches; source_ids may not be in request order")

    print("\nMisses (not found, or found but not a hit):")
    for r in results:
        if not (r["found"] and r["hit"]):
            print(f"- {r['q']}: found={r['found']} hit={r['hit']} returned={r['returned']}; "
                  f"hits returned: {r['matches']}")
    for r in corr_results:
        if not r["present"]:
            print(f"- {r['q']}: old_found={r['old_found']} new_found={r['new_found']}")
    lists = {}
    for r in results:
        for k, v in (r["body"].get("evidence") or {}).items():
            if isinstance(v, list) and v:
                lists[k] = lists.get(k, 0) + 1
    print("Evidence lists that were non-empty (questions):", lists)

    with open(OUT, "w") as f:
        json.dump({"run": RUN, "owner": OWNER, "wait": WAIT, "notes_wait": notes_wait, "results": results,
                   "corrections": corr_results}, f, indent=1, default=str)
    print(f"\nFull replies saved to {OUT} (for the optional answer-right step).")


asyncio.run(main())
