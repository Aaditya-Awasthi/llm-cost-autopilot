from pathlib import Path

import joblib
import yaml
from pydantic import BaseModel, Field, model_validator

from autopilot.registry import ModelConfig, load_registry

ROUTING_PATH = Path(__file__).resolve().parents[2] / "config" / "routing.yaml"
CLASSIFIER_PATH = Path(__file__).resolve().parents[2] / "models" / "classifier.joblib"


class QualityThreshold(BaseModel):
    min_agreement: float | None = Field(default=None, ge=0, le=1)
    min_judge_score: float | None = Field(default=None, ge=1, le=5)


class RoutingConfig(BaseModel):
    tiers: dict[int, str]
    fallback_tier: int
    min_confidence: float = Field(ge=0, le=1)
    reference_model: str
    judge_model: str
    min_judge_score: int = Field(default=4, ge=1, le=5)
    verify_sample_rate: float = Field(default=0.2, ge=0, le=1)
    quality_thresholds: dict[str, QualityThreshold] = {}

    @model_validator(mode="after")
    def check_tiers(self):
        if set(self.tiers) != {1, 2, 3}:
            raise ValueError("tiers must be exactly 1, 2 and 3")
        if self.fallback_tier not in self.tiers:
            raise ValueError("fallback_tier must be one of the tiers")
        return self


class RoutingDecision(BaseModel):
    tier: int
    chosen_model: str
    confidence: float
    reason: str


def check_models_exist(config: RoutingConfig, registry: dict[str, ModelConfig]) -> None:
    names = [*config.tiers.values(), config.reference_model, config.judge_model]
    unknown = [name for name in names if name not in registry]
    if unknown:
        raise ValueError(f"routing config uses models not in models.yaml: {unknown}")


def load_routing_config(
    path: Path = ROUTING_PATH, registry: dict[str, ModelConfig] | None = None
) -> RoutingConfig:
    config = RoutingConfig(**yaml.safe_load(path.read_text(encoding="utf-8")))
    check_models_exist(config, registry if registry is not None else load_registry())
    return config


class Router:
    def __init__(self, classifier, routing: RoutingConfig):
        self.classifier = classifier
        self.routing = routing

    def route(self, prompt: str) -> RoutingDecision:
        probabilities = self.classifier.predict_proba([prompt])[0]
        best = int(probabilities.argmax())
        tier = int(self.classifier.classes_[best])
        confidence = float(probabilities[best])
        reason = f"classifier predicted tier {tier}"

        if confidence < self.routing.min_confidence:
            tier = self.routing.fallback_tier
            reason = f"low confidence ({confidence:.2f}), escalated to tier {tier}"

        return RoutingDecision(
            tier=tier,
            chosen_model=self.routing.tiers[tier],
            confidence=confidence,
            reason=reason,
        )


def load_router() -> Router:
    return Router(joblib.load(CLASSIFIER_PATH), load_routing_config())