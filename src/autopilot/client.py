import time

from langchain.chat_models import init_chat_model
from pydantic import BaseModel, ConfigDict

from autopilot.registry import ModelConfig


class Response(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    cost_usd: float
    model_id: str


def calculate_cost(config: ModelConfig, input_tokens: int, output_tokens: int) -> float:
    total = (
        input_tokens * config.input_price_per_million
        + output_tokens * config.output_price_per_million
    )
    return total / 1_000_000


def send_request(prompt: str, config: ModelConfig) -> Response:
    model = init_chat_model(config.model_id, model_provider=config.provider)
    start = time.perf_counter()
    reply = model.invoke(prompt)
    latency = time.perf_counter() - start

    usage = reply.usage_metadata or {}
    input_tokens = usage.get("input_tokens", 0)
    output_tokens = usage.get("output_tokens", 0)

    return Response(
        text=reply.text,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_s=latency,
        cost_usd=calculate_cost(config, input_tokens, output_tokens),
        model_id=config.model_id,
    )