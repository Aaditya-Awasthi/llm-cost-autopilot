import asyncio

from dotenv import load_dotenv

from autopilot.db import Database
from autopilot.registry import load_registry
from autopilot.router import load_router
from autopilot.service import Autopilot

load_dotenv()
service = Autopilot(load_router(), load_registry(), Database(), sample_rate=1.0)

PROMPTS = [
    "Extract the email address: Write to support@shop.in for refunds.",
    "Compare SQL and NoSQL databases in a short table.",
    "Design a rate limiter for a public API and discuss the trade-offs.",
]


async def main():
    for prompt in PROMPTS:
        request_id, response, decision = service.answer(prompt)
        print(f"\n[{request_id}] {decision.chosen_model}: {response.text[:60]!r}")
        if service.should_verify(decision):
            result = await service.check(request_id, prompt, response, decision)
            print(f"    verified: score {result.score}, passed={result.passed}")
        print("    log row:", service.db.fetch(request_id))


asyncio.run(main())