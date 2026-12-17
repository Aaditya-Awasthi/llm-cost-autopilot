from functools import lru_cache

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from autopilot.features import extract_features


def hand_features(prompts):
    return pd.DataFrame([extract_features(p).model_dump() for p in prompts])


@lru_cache(maxsize=1)
def _encoder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")


def embed(prompts):
    return _encoder().encode(list(prompts))


def build_candidates() -> dict[str, Pipeline]:
    return {
        "logistic": make_pipeline(
            FunctionTransformer(hand_features),
            StandardScaler(),
            LogisticRegression(max_iter=1000),
        ),
        "forest": make_pipeline(
            FunctionTransformer(hand_features),
            RandomForestClassifier(n_estimators=200, min_samples_leaf=3, random_state=42),
        ),
        "minilm_logistic": make_pipeline(
            FunctionTransformer(embed),
            LogisticRegression(max_iter=1000),
        ),
    }