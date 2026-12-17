from pydantic import BaseModel
from sklearn.model_selection import StratifiedKFold, train_test_split

FOLDS = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


class ModelResult(BaseModel):
    name: str
    train_accuracy: float
    cv_accuracy: float
    latency_ms: float


def split(prompts: list[str], tiers: list[int]):
    return train_test_split(
        prompts, tiers, test_size=0.2, stratify=tiers, random_state=42
    )


def choose_best(results: list[ModelResult], tolerance: float = 0.03) -> ModelResult:
    """Fastest model among those within `tolerance` of the top accuracy."""
    top = max(r.cv_accuracy for r in results)
    close = [r for r in results if r.cv_accuracy >= top - tolerance- 1e-9]
    return min(close, key=lambda r: r.latency_ms)