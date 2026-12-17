from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "config" / "models.yaml"


@dataclass(frozen=True)
class ModelConfig:
    provider: str
    model_id: str
    input_price_per_million: float
    output_price_per_million: float
    quality_tier: str
    avg_latency_s: float | None = None  # we'll measure this in 1C


def load_registry(path: Path = DEFAULT_PATH) -> dict[str, ModelConfig]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {name: ModelConfig(**fields) for name, fields in data["models"].items()}