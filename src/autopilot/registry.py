from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "config" / "models.yaml"


class ModelConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: str
    model_id: str
    input_price_per_million: float = Field(ge=0)
    output_price_per_million: float = Field(ge=0)
    quality_tier: str
    avg_latency_s: float | None = None


def load_registry(path: Path = DEFAULT_PATH) -> dict[str, ModelConfig]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {name: ModelConfig(**fields) for name, fields in data["models"].items()}