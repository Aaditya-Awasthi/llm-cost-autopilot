from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field


class LabeledPrompt(BaseModel):
    prompt: str = Field(min_length=1)
    tier: int = Field(ge=1, le=3)


def load_dataset(path: Path) -> list[LabeledPrompt]:
    frame = pd.read_csv(path, encoding="utf-8-sig")
    return [LabeledPrompt(**row) for row in frame.to_dict(orient="records")]