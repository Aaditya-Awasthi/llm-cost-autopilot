from contextlib import asynccontextmanager
from typing import Literal

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from autopilot.db import Database
from autopilot.registry import load_registry
from autopilot.router import load_router
from autopilot.service import Autopilot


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

    return app


app = create_app()