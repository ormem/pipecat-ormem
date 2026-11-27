"""Where OrmemMemoryService goes in a Pipecat pipeline (snippet, not a full bot)."""

import os

from ormem_pipecat import OrmemMemoryService

memory = OrmemMemoryService(
    api_key=os.environ["ORMEM_API_KEY"],
    owner=caller_phone_number,  # noqa: F821 - a stable ID for this user
    session_id=call_id,  # noqa: F821
    user_name=caller_name,  # noqa: F821
    params=OrmemMemoryService.InputParams(recall_timeout=1.5, evidence_budget=800),
)

pipeline = Pipeline(  # noqa: F821
    [
        transport.input(),  # noqa: F821
        stt,  # noqa: F821
        context_aggregator.user(),  # noqa: F821
        memory,  # <- between the user aggregator and the LLM
        llm,  # noqa: F821
        tts,  # noqa: F821
        transport.output(),  # noqa: F821
        context_aggregator.assistant(),  # noqa: F821
    ]
)
