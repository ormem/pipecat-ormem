"""Ormem long-term memory for Pipecat voice agents.

Drop OrmemMemoryService between the user context aggregator and the LLM.
On every user turn it:

1. looks up what Ormem remembers about this user (``POST /v1/context``) and
   puts it into the LLM context, but gives up after ``recall_timeout``
   seconds so the caller never waits on memory;
2. saves the new user and assistant messages (``POST /v1/memories``) in the
   background, so saving never delays the reply.

Retries are safe: every message carries an idempotency key, so Ormem
skips anything it has already stored.
"""

import asyncio
import json
from datetime import datetime, timezone
from typing import Any

import aiohttp
from loguru import logger
from pydantic import BaseModel, Field

from pipecat.frames.frames import Frame, LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext, LLMSpecificMessage
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

DEFAULT_BASE_URL = "https://app.ormem.app"
_MEMORY_TAG = "[ormem]"


class OrmemMemoryService(FrameProcessor):
    """Gives a Pipecat agent memory of each user across calls, via Ormem."""

    class InputParams(BaseModel):
        """Settings for OrmemMemoryService.

        Parameters:
            recall_timeout: Seconds to wait for memories before replying
                without them. Keep this low for voice.
            evidence_budget: Upper bound on memory tokens per turn (Ormem's
                ``evidence_budget``; 500 or more).
            store_timeout: Seconds allowed for a background save.
            memory_prefix: Text placed before the memories in the context.
            add_as_system_message: Insert memories as a "developer" message
                (default) instead of a "user" message.
            position: Index to insert the memory message at. Default (None):
                just before the latest user message, so memories sit next to
                the question and the earlier conversation is left unchanged.
            agent_name: Speaker name stored for assistant messages.
            max_memories: Optionally trim to N memories per turn, keeping
                ``"match": true`` hits first. Off by default: Ormem's list is
                grouped by conversation, so cutting by position can drop a
                correction (which always comes after what it corrects).
            conflict_note: Told to the LLM so corrections win over the
                memories they replace.
        """

        recall_timeout: float = Field(default=1.5, gt=0)
        evidence_budget: int = Field(default=800, ge=500)
        store_timeout: float = Field(default=30.0, gt=0)
        memory_prefix: str = Field(
            default="What you remember about this user from earlier conversations:\n"
        )
        add_as_system_message: bool = True
        position: int | None = Field(default=None, ge=0)
        agent_name: str = "assistant"
        max_memories: int | None = Field(default=None, ge=1)
        conflict_note: str = Field(
            default="If two memories disagree, the more recent one (later date) is the current truth."
        )

    def __init__(
        self,
        *,
        api_key: str,
        owner: str,
        session_id: str,
        user_name: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        params: InputParams | None = None,
        session: aiohttp.ClientSession | None = None,
    ):
        """Create the service.

        Args:
            api_key: Ormem API key (keep it on your server).
            owner: Stable ID of the user whose memories these are, e.g. the
                caller's phone number or your user ID.
            session_id: ID of this call or conversation.
            user_name: Speaker name stored for the user's messages.
            base_url: Ormem API base URL.
            params: Tuning options.
            session: Optional shared aiohttp session.
        """
        super().__init__()
        if not api_key:
            raise ValueError("api_key is required")
        if not owner or "~" in owner or len(owner) > 200:
            raise ValueError("owner must be 1-200 characters and must not contain '~'")
        self._api_key = api_key
        self._owner = owner
        self._session_id = session_id
        self._user_name = user_name or owner
        self._base_url = base_url.rstrip("/")
        self._params = params or OrmemMemoryService.InputParams()
        self._session = session
        self._owns_session = session is None
        self._stored_count = 0
        self._last_query: str | None = None
        self._pending: set[asyncio.Task] = set()

    # ---- HTTP -----------------------------------------------------------

    async def _http(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(trust_env=True)
            self._owns_session = True
        return self._session

    async def _post(self, path: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
        http = await self._http()
        async with http.post(
            f"{self._base_url}{path}",
            json=body,
            headers={"Authorization": f"Bearer {self._api_key}"},
            timeout=aiohttp.ClientTimeout(total=timeout),
        ) as resp:
            data = await resp.json(content_type=None)
            if resp.status >= 400:
                detail = data.get("detail") if isinstance(data, dict) else data
                raise RuntimeError(f"Ormem {path} returned {resp.status}: {detail}")
            return data

    async def cleanup(self):
        """Finish pending saves (so the end of a call isn't lost), then close."""
        await super().cleanup()
        if self._pending:
            done, pending = await asyncio.wait(self._pending, timeout=self._params.store_timeout)
            for task in pending:
                task.cancel()
            if pending:
                logger.warning(f"Ormem: {len(pending)} save(s) still running at shutdown were cancelled")
        if self._owns_session and self._session and not self._session.closed:
            await self._session.close()

    # ---- Recall ---------------------------------------------------------

    async def fetch_context(self, question: str) -> dict[str, Any] | None:
        """Ask Ormem for memories relevant to ``question``.

        Returns None if Ormem is slow (beyond ``recall_timeout``) or fails,
        so the agent can always reply without memory.
        """
        try:
            return await asyncio.wait_for(
                self._post(
                    "/v1/context",
                    {
                        "owner": self._owner,
                        "question": question,
                        "evidence_budget": self._params.evidence_budget,
                    },
                    timeout=self._params.recall_timeout + 1,
                ),
                timeout=self._params.recall_timeout,
            )
        except asyncio.TimeoutError:
            logger.warning(
                f"Ormem recall took over {self._params.recall_timeout}s; replying without memory"
            )
        except Exception as e:
            logger.error(f"Ormem recall failed: {e}")
        return None

    # Evidence lists in a /v1/context response, most distilled first.
    _EVIDENCE_KEYS = (
        "facts",
        "entity_memories",
        "raw_memories",
        "expanded_episodes",
        "episode_candidates",
        "notes",
    )
    _TEXT_KEYS = ("text", "fact", "summary", "body", "content", "note", "memory")
    _WHEN_KEYS = ("timestamp", "happened_at", "when", "date")

    @classmethod
    def _format_item(cls, item: Any, exclude: str | None = None) -> str | None:
        if isinstance(item, str):
            if exclude and item.strip() == exclude.strip():
                return None
            return f"- {item.strip()}" if item.strip() else None
        if not isinstance(item, dict):
            return f"- {json.dumps(item, ensure_ascii=False)}"
        text = next((item[k] for k in cls._TEXT_KEYS if isinstance(item.get(k), str) and item[k].strip()), None)
        if text is None:
            return f"- {json.dumps(item, ensure_ascii=False)[:500]}"
        if exclude and text.strip() == exclude.strip():
            return None
        meta = []
        if item.get("speaker"):
            meta.append(str(item["speaker"]))
        when = next((item[k] for k in cls._WHEN_KEYS if item.get(k)), None)
        if when:
            meta.append(str(when))
        if item.get("received_from"):
            meta.append(f"received from {item['received_from']}")
        if item.get("fidelity") in ("gist", "trace"):
            meta.append(f"{item['fidelity']}, not a quote")
        return f"- {text.strip()}" + (f" ({', '.join(meta)})" if meta else "")

    @classmethod
    def format_evidence(
        cls,
        data: dict[str, Any],
        exclude: str | None = None,
        max_memories: int | None = None,
        conflict_note: str | None = None,
    ) -> str:
        """Turn a /v1/context response into plain text for the LLM.

        Lists memories oldest to newest with dates, so a correction reads
        after the memory it corrects. If ``max_memories`` is set, real hits
        (``"match": true``) are kept before context lines. ``exclude`` drops the user's current message if
        it was already stored.
        """
        picked: list[tuple[int, str, str]] = []  # (position, when, line)
        hit_ranks: set[int] = set()
        seen: set[str] = set()

        def add(item: Any):
            line = cls._format_item(item, exclude)
            if not line or line in seen:
                return
            seen.add(line)
            when = ""
            if isinstance(item, dict):
                when = str(next((item[k] for k in cls._WHEN_KEYS if item.get(k)), ""))
                if item.get("match"):
                    hit_ranks.add(len(picked))
            picked.append((len(picked), when, line))

        evidence = data.get("evidence")
        if isinstance(evidence, str) and evidence.strip():
            picked.append((0, "", evidence.strip()))
        elif isinstance(evidence, dict):
            keys = list(cls._EVIDENCE_KEYS) + [
                k for k, v in evidence.items() if k not in cls._EVIDENCE_KEYS and isinstance(v, list)
            ]
            for key in keys:
                for item in evidence.get(key) or []:
                    add(item)
        elif isinstance(evidence, list):
            for item in evidence:
                add(item)

        if not picked:
            return ""
        if max_memories and len(picked) > max_memories:
            # Keep real hits ("match": true) first, then context lines, in
            # Ormem's order. Never cut by list position alone: the list is
            # grouped by conversation, not ranked.
            hits = [p for p in picked if p[0] in hit_ranks]
            rest = [p for p in picked if p[0] not in hit_ranks]
            picked = (hits + rest)[:max_memories]
        # Oldest first; undated items keep Ormem's order at the end.
        picked.sort(key=lambda p: (p[1] == "", p[1], p[0]))

        lines: list[str] = []
        instructions = data.get("instructions")
        if isinstance(instructions, str) and instructions.strip():
            lines.append(instructions.strip())
        if conflict_note:
            lines.append(conflict_note)
        lines.append("Memories, oldest first:")
        lines.extend(p[2] for p in picked)
        hints = data.get("tone_hints")
        if isinstance(hints, list) and hints:
            lines.append("Tone hints: " + "; ".join(str(h) for h in hints))
        return "\n".join(lines)

    def _insert_memories(self, context: LLMContext, text: str):
        messages = [
            m
            for m in context.get_messages()
            if isinstance(m, LLMSpecificMessage)
            or not (isinstance(m.get("content"), str) and m["content"].startswith(_MEMORY_TAG))
        ]
        role = "developer" if self._params.add_as_system_message else "user"
        message = {"role": role, "content": f"{_MEMORY_TAG} {self._params.memory_prefix}{text}"}
        if self._params.position is None:
            # Just before the latest user message: close to the question, and the
            # earlier conversation stays an unchanged prefix (good for prompt caching).
            pos = len(messages)
            for i in range(len(messages) - 1, -1, -1):
                m = messages[i]
                if not isinstance(m, LLMSpecificMessage) and m.get("role") == "user":
                    pos = i
                    break
        else:
            pos = max(0, min(self._params.position, len(messages)))
        messages.insert(pos, message)
        context.set_messages(messages)

    # ---- Store ----------------------------------------------------------

    def _new_messages(self, context: LLMContext) -> list[dict[str, Any]]:
        convo = [
            m
            for m in context.get_messages()
            if not isinstance(m, LLMSpecificMessage)
            and m.get("role") in ("user", "assistant")
            and isinstance(m.get("content"), str)
            and not m["content"].startswith(_MEMORY_TAG)
            and m["content"].strip()
        ]
        now = datetime.now(timezone.utc).isoformat()
        out = []
        for i, m in enumerate(convo[self._stored_count :], start=self._stored_count):
            out.append(
                {
                    "body": m["content"],
                    "speaker": self._user_name if m["role"] == "user" else self._params.agent_name,
                    "happened_at": now,
                    "session_id": self._session_id,
                    "idempotency_key": f"{self._session_id}:{i}",
                }
            )
        self._stored_count = len(convo)
        return out

    async def _store(self, memories: list[dict[str, Any]]):
        try:
            for start in range(0, len(memories), 50):
                result = await self._post(
                    "/v1/memories",
                    {"owner": self._owner, "memories": memories[start : start + 50]},
                    timeout=self._params.store_timeout,
                )
                logger.debug(f"Ormem stored {result.get('stored')} messages")
        except Exception as e:
            logger.error(f"Ormem store failed: {e}")

    # ---- Pipeline -------------------------------------------------------

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Add memories to each LLM context frame and save new messages."""
        await super().process_frame(frame, direction)

        if not isinstance(frame, LLMContextFrame):
            await self.push_frame(frame, direction)
            return

        context = frame.context
        try:
            latest = None
            for m in reversed(context.get_messages()):
                if isinstance(m, LLMSpecificMessage):
                    continue
                if m.get("role") == "user" and isinstance(m.get("content"), str):
                    if not m["content"].startswith(_MEMORY_TAG):
                        latest = m["content"]
                        break

            # Recall first, then save: if the save landed first, the user's
            # current question would come back as one of its own "memories".
            to_store = self._new_messages(context)

            if latest and latest != self._last_query:
                self._last_query = latest
                data = await self.fetch_context(latest)
                if data:
                    text = self.format_evidence(
                        data,
                        exclude=latest,
                        max_memories=self._params.max_memories,
                        conflict_note=self._params.conflict_note,
                    )
                    if text:
                        self._insert_memories(context, text)

            if to_store:
                task = self.create_task(self._store(to_store), name="ormem_store")
                self._pending.add(task)
                task.add_done_callback(self._pending.discard)
        except Exception as e:
            await self.push_error(error_msg=f"Ormem memory error: {e}", exception=e)

        await self.push_frame(frame, direction)
