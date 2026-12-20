import random

from autopilot.client import Response, send_request
from autopilot.db import Database, RequestLog
from autopilot.registry import ModelConfig
from autopilot.router import Router, RoutingDecision
from autopilot.verifier import Verification, verify


class Autopilot:
    def __init__(
        self,
        router: Router,
        registry: dict[str, ModelConfig],
        db: Database,
        sample_rate: float | None = None,
    ):
        self.router = router
        self.routing = router.routing
        self.registry = registry
        self.db = db
        self.sample_rate = (
            self.routing.verify_sample_rate if sample_rate is None else sample_rate
        )

    def answer(self, prompt: str) -> tuple[int, Response, RoutingDecision]:
        """Route, call the chosen model, log it. This is what the user waits for."""
        decision = self.router.route(prompt)
        response = send_request(prompt, self.registry[decision.chosen_model])
        request_id = self.db.log_request(
            RequestLog(
                prompt=prompt,
                tier=decision.tier,
                routed_model=decision.chosen_model,
                confidence=decision.confidence,
                cost_usd=response.cost_usd,
                latency_s=response.latency_s,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
            )
        )
        return request_id, response, decision

    def should_verify(self, decision: RoutingDecision) -> bool:
        if decision.chosen_model == self.routing.reference_model:
            return False  # nothing stronger to compare against
        return random.random() < self.sample_rate

    async def check(
        self, request_id: int, prompt: str, response: Response, decision: RoutingDecision
    ) -> Verification:
        """Background job: verify, and escalate if the cheap answer fell short."""
        verification = await verify(
            prompt,
            response,
            self.registry[self.routing.reference_model],
            self.registry[self.routing.judge_model],
            min_score=self.routing.min_judge_score,
        )
        if verification.passed:
            self.db.record_verification(request_id, verification.score,verifier_cost_usd=verification.verifier_cost_usd)
        else:
            self.db.record_verification(
                request_id,
                verification.score,
                escalated_model=self.routing.reference_model,
                cost_delta_usd=verification.reference_cost_usd - response.cost_usd,
                verifier_cost_usd=verification.verifier_cost_usd,
            )
        return verification