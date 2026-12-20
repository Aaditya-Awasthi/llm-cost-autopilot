import asyncio
import sys
from pathlib import Path

from dotenv import load_dotenv

from autopilot.comparison import split
from autopilot.dataset import load_dataset
from autopilot.db import Database
from autopilot.registry import load_registry
from autopilot.router import load_router
from autopilot.service import Autopilot

load_dotenv()
count = int(sys.argv[1]) if len(sys.argv) > 1 else 20
sample_rate = float(sys.argv[2]) if len(sys.argv) > 2 else 0.3

rows = load_dataset(Path("data/labeled_prompts.csv"))
_, held_out, _, _ = split([r.prompt for r in rows], [r.tier for r in rows])
service = Autopilot(load_router(), load_registry(), Database(), sample_rate=sample_rate)


async def main():
    for index, prompt in enumerate(held_out[:count], start=1):
        try:
            request_id, response, decision = service.answer(prompt)
            note = ""
            if service.should_verify(decision):
                result = await service.check(request_id, prompt, response, decision)
                note = f", verified {result.score}/5"
            print(f"[{index}/{count}] {decision.chosen_model}{note}")
        except Exception as error:  # noqa: BLE001 - keep going if one call fails
            print(f"[{index}/{count}] FAILED: {error}")
        await asyncio.sleep(2)  # stay under free-tier rate limits


asyncio.run(main())