"""pipecat-ormem demo: the bot remembers a correction across two calls.

Text mode, real Pipecat pipeline: OrmemMemoryService -> LLM -> printer.

Needs ORMEM_API_KEY, plus BEDROCK_API_KEY (Kimi K3 on AWS Bedrock) or OPENAI_API_KEY.

    python examples/demo.py [--env-file path/to/.env]
"""

import argparse
import asyncio
import os
import sys
import time

from loguru import logger

logger.remove()  # keep the screen clean for the demo

from pipecat.frames.frames import LLMContextFrame, LLMFullResponseEndFrame, LLMTextFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.workers.runner import WorkerRunner

from ormem_pipecat import OrmemMemoryService

SYSTEM = "You are a friendly voice assistant. Keep answers short: one or two sentences."
OWNER = f"demo-{int(time.time())}"


def load_env_file(path: str):
    """Load KEY=value lines (``export`` allowed) without printing them."""
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.removeprefix("export ").split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def make_llm():
    """Kimi K3 on Bedrock if BEDROCK_API_KEY is set, else OpenAI."""
    if os.environ.get("BEDROCK_API_KEY"):
        from pipecat.services.aws.llm import AWSBedrockLLMService

        os.environ.setdefault("AWS_BEARER_TOKEN_BEDROCK", os.environ["BEDROCK_API_KEY"])
        model = os.environ.get("BEDROCK_MODEL", "us.moonshotai.kimi-k3")
        llm = AWSBedrockLLMService(
            settings=AWSBedrockLLMService.Settings(model=model, system_instruction=SYSTEM),
            aws_region=os.environ.get("BEDROCK_REGION", "us-east-1"),
        )
        return llm, f"{model} on AWS Bedrock"
    if os.environ.get("OPENAI_API_KEY"):
        from pipecat.services.openai.llm import OpenAILLMService

        model = os.environ.get("OPENAI_MODEL", "gpt-4.1-mini")
        llm = OpenAILLMService(
            api_key=os.environ["OPENAI_API_KEY"],
            settings=OpenAILLMService.Settings(model=model, system_instruction=SYSTEM),
        )
        return llm, f"{model} on OpenAI"
    sys.exit("Set BEDROCK_API_KEY or OPENAI_API_KEY (or pass --env-file).")


class Printer(FrameProcessor):
    """Prints the bot's reply and signals when it is complete."""

    def __init__(self):
        super().__init__()
        self.reply: list[str] = []
        self.done = asyncio.Event()

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMTextFrame):
            self.reply.append(frame.text)
        elif isinstance(frame, LLMFullResponseEndFrame):
            self.done.set()
        await self.push_frame(frame, direction)


class Timer(FrameProcessor):
    """Records when the context leaves the memory service (lookup done)."""

    def __init__(self):
        super().__init__()
        self.at = 0.0

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame):
            self.at = time.monotonic()
        await self.push_frame(frame, direction)


async def call(name: str, session_id: str, lines: list[str], show_lookup: bool = False):
    """Run one call: a fresh pipeline and context, same Ormem owner."""
    print(f"\n=== {name} ===", flush=True)
    memory = OrmemMemoryService(
        api_key=os.environ["ORMEM_API_KEY"], owner=OWNER, session_id=session_id, user_name="Caller"
    )
    llm, _ = make_llm()
    timer, printer = Timer(), Printer()
    worker = PipelineWorker(Pipeline([memory, timer, llm, printer]))
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    running = asyncio.create_task(runner.run())

    context = LLMContext()
    for text in lines:
        print(f"Caller: {text}", flush=True)
        context.add_message({"role": "user", "content": text})
        printer.reply, printer.done = [], asyncio.Event()
        start = time.monotonic()
        await worker.queue_frame(LLMContextFrame(context=context))
        await printer.done.wait()
        reply = "".join(printer.reply).strip()
        context.add_message({"role": "assistant", "content": reply})
        print(f"Bot:    {reply}", flush=True)
        if show_lookup:
            print(f"        (memory lookup: {timer.at - start:.2f} s)", flush=True)
        await asyncio.sleep(1)

    await worker.stop_when_done()  # waits for background saves
    await running


async def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--env-file", help="file with ORMEM_API_KEY and an LLM key")
    args = parser.parse_args()
    if args.env_file:
        load_env_file(args.env_file)
    if not os.environ.get("ORMEM_API_KEY"):
        sys.exit("Set ORMEM_API_KEY (or pass --env-file).")

    _, llm_name = make_llm()
    print(f"pipecat-ormem demo · LLM: {llm_name} · user: {OWNER}")

    await call("Call 1", "call-1", [
        "I parked on level two, spot B14.",
        "Actually, I moved the car to level three, spot C7.",
    ])
    print("\n... call ends. Next day, a new call ...", flush=True)
    await asyncio.sleep(3)
    await call("Call 2 (new session, no shared context)", "call-2", ["Where did I park?"], show_lookup=True)


if __name__ == "__main__":
    asyncio.run(main())
