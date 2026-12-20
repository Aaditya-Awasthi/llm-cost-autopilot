import asyncio
import re

from pydantic import BaseModel, Field

from autopilot.client import Response, send_request
from autopilot.registry import ModelConfig

JUDGE_TEMPLATE = """You are grading a candidate answer against a reference answer.

Question:
{prompt}

Reference answer:
{reference}

Candidate answer:
{candidate}

Rate how well the candidate matches the reference in correctness and
completeness, from 1 (wrong) to 5 (equivalent or better).
Reply with only the number."""


class Verification(BaseModel):
    score: int = Field(ge=1, le=5)
    passed: bool
    reference_model: str
    verifier_cost_usd: float
    reference_text: str
    reference_cost_usd: float


def parse_score(text: str) -> int | None:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    match = re.search(r"[1-5]", text)
    return int(match.group()) if match else None


async def verify(
    prompt: str,
    candidate: Response,
    reference_config: ModelConfig,
    judge_config: ModelConfig,
    min_score: int = 4,
) -> Verification:
    reference = await asyncio.to_thread(send_request, prompt, reference_config)
    judge_prompt = JUDGE_TEMPLATE.format(
        prompt=prompt, reference=reference.text, candidate=candidate.text
    )
    verdict = await asyncio.to_thread(send_request, judge_prompt, judge_config)

    score = parse_score(verdict.text)
    if score is None:
        raise ValueError(f"judge returned no score: {verdict.text!r}")

    return Verification(
        score=score,
        passed=score >= min_score,
        reference_model=reference_config.model_id,
        reference_text=reference.text,
        reference_cost_usd=reference.cost_usd,
        verifier_cost_usd=reference.cost_usd + verdict.cost_usd,
    )