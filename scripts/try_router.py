from dotenv import load_dotenv

from autopilot.client import send_request
from autopilot.registry import load_registry
from autopilot.router import load_router

load_dotenv()
router = load_router()
registry = load_registry()

PROMPTS = [
    "Convert this date to YYYY-MM-DD: 5 March 2026",
    "Summarize the difference between a list and a tuple.",
    "Design a rate limiter for a public API and discuss the trade-offs.",
]

for prompt in PROMPTS:
    decision = router.route(prompt)
    print(f"\n{prompt}\n -> {decision.chosen_model} ({decision.reason})")
    result = send_request(prompt, registry[decision.chosen_model])
    print(f"    cost ${result.cost_usd:.6f}, {result.latency_s:.2f}s")