import secrets
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from autopilot.config import Settings
from autopilot.db import Database
from autopilot.registry import load_registry
from autopilot.router import RoutingConfig, check_models_exist, load_router
from autopilot.service import Autopilot
from autopilot.stats import Stats, compute_stats


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class CompletionRequest(BaseModel):
    messages: list[Message] = Field(min_length=1)


class Choice(BaseModel):
    index: int
    message: Message
    finish_reason: str


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class AutopilotInfo(BaseModel):
    request_id: int
    tier: int
    model: str
    confidence: float
    reason: str
    cost_usd: float
    latency_s: float
    verification_queued: bool


class CompletionResponse(BaseModel):
    object: str = "chat.completion"
    model: str
    choices: list[Choice]
    usage: Usage
    autopilot: AutopilotInfo


class ModelInfo(BaseModel):
    name: str
    provider: str
    model_id: str
    input_price_per_million: float
    output_price_per_million: float
    quality_tier: str

class RoutingUpdate(BaseModel):
    tiers: dict[int, str] | None = None
    min_confidence: float | None = Field(default=None, ge=0, le=1)
    verify_sample_rate: float | None = Field(default=None, ge=0, le=1)

def messages_to_prompt(messages: list[Message]) -> str:
    if len(messages) == 1:
        return messages[0].content
    return "\n".join(f"{m.role}: {m.content}" for m in messages)


def create_app(service: Autopilot | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.service is None:
            load_dotenv()
            app.state.service = Autopilot(load_router(), load_registry(), Database())
        yield

    app = FastAPI(title="LLM Cost Autopilot", version="0.1.0", lifespan=lifespan)
    app.state.service = service

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/v1/models")
    def list_models(request: Request) -> dict:
        registry = request.app.state.service.registry
        return {
            "models": [
                ModelInfo(name=name, **config.model_dump(exclude={"avg_latency_s"}))
                for name, config in registry.items()
            ]
        }

    @app.post("/v1/completions", response_model=CompletionResponse)
    def create_completion(
        body: CompletionRequest, background: BackgroundTasks, request: Request
    ) -> CompletionResponse:
        service: Autopilot = request.app.state.service
        prompt = messages_to_prompt(body.messages)

        try:
            request_id, response, decision = service.answer(prompt)
        except Exception as error:  # noqa: BLE001 - report provider failures as 502
            raise HTTPException(status_code=502, detail=f"Model call failed: {error}")

        queued = service.should_verify(decision)
        if queued:
            background.add_task(service.check, request_id, prompt, response, decision)

        return CompletionResponse(
            model=response.model_id,
            choices=[
                Choice(
                    index=0,
                    message=Message(role="assistant", content=response.text),
                    finish_reason="stop",
                )
            ],
            usage=Usage(
                prompt_tokens=response.input_tokens,
                completion_tokens=response.output_tokens,
                total_tokens=response.input_tokens + response.output_tokens,
            ),
            autopilot=AutopilotInfo(
                request_id=request_id,
                tier=decision.tier,
                model=decision.chosen_model,
                confidence=decision.confidence,
                reason=decision.reason,
                cost_usd=response.cost_usd,
                latency_s=response.latency_s,
                verification_queued=queued,
            ),
        )
    
    @app.get("/v1/stats")
    def stats(request: Request) -> Stats:
        service: Autopilot = request.app.state.service
        reference = service.registry[service.routing.reference_model]
        return compute_stats(service.db.fetch_all(), reference)

    @app.get("/v1/routing-config")
    def get_routing_config(request: Request) -> RoutingConfig:
        return request.app.state.service.routing

    @app.put("/v1/routing-config")
    def update_routing_config(
        update: RoutingUpdate,
        request: Request,
        x_admin_key: Annotated[str | None, Header()] = None,
    ) -> RoutingConfig:
        admin_key = Settings().admin_key
        if not admin_key or not secrets.compare_digest(x_admin_key or "", admin_key):
            raise HTTPException(status_code=403, detail="Invalid or missing admin key")

        service: Autopilot = request.app.state.service
        merged = service.routing.model_dump()
        changes = update.model_dump(exclude_none=True)
        merged["tiers"] = {**merged["tiers"], **changes.pop("tiers", {})}
        merged.update(changes)

        try:
            new_config = RoutingConfig(**merged)
            check_models_exist(new_config, service.registry)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error))

        service.router.routing = new_config
        service.routing = new_config
        if "verify_sample_rate" in changes:
            service.sample_rate = new_config.verify_sample_rate
        return new_config
    
    return app


app = create_app()