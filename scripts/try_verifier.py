import asyncio

from dotenv import load_dotenv

from autopilot.client import send_request
from autopilot.registry import load_registry
from autopilot.router import load_router
from autopilot.verifier import verify

load_dotenv()
router = load_router()
registry = load_registry()
large = registry["groq-large"]
judge = registry["judge-qwen"]

PROMPTS = [
    "Convert this date to YYYY-MM-DD: 5 March 2026",
    "Summarize the difference between a list and a tuple.",
]


async def main():
    for prompt in PROMPTS:
        decision = router.route(prompt)
        answer = send_request(prompt, registry[decision.chosen_model])
        print(f"\n{prompt}\n -> {decision.chosen_model}: {answer.text[:80]!r}")

        if decision.tier == 3:
            print("    top tier, nothing to verify")
            continue

        result = await verify(prompt, answer, large, judge)
        print(f"    judge score {result.score}/5, passed={result.passed}")


asyncio.run(main())