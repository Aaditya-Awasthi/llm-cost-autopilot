import statistics
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import cross_validate

from autopilot.comparison import FOLDS, ModelResult, choose_best, split
from autopilot.dataset import load_dataset
from autopilot.pipelines import build_candidates


def median_latency_ms(model, prompts):
    model.predict(prompts[:1])  # warm-up
    times = []
    for prompt in prompts[:30]:
        start = time.perf_counter()
        model.predict([prompt])
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


rows = load_dataset(Path("data/labeled_prompts.csv"))
x_train, x_test, y_train, y_test = split(
    [r.prompt for r in rows], [r.tier for r in rows]
)

candidates = build_candidates(include_setfit="--setfit" in sys.argv)
results = []
for name, model in candidates.items():
    scores = cross_validate(model, x_train, y_train, cv=FOLDS, return_train_score=True)
    model.fit(x_train, y_train)
    results.append(
        ModelResult(
            name=name,
            train_accuracy=scores["train_score"].mean(),
            cv_accuracy=scores["test_score"].mean(),
            latency_ms=median_latency_ms(model, x_train),
        )
    )

table = pd.DataFrame([r.model_dump() for r in results])
print(table.round(3).to_string(index=False))
Path("results").mkdir(exist_ok=True)
table.to_csv("results/model_comparison.csv", index=False)

best = choose_best(results)
predicted = candidates[best.name].predict(x_test)
print("\nbest:", best.name)
print(classification_report(y_test, predicted))
print(confusion_matrix(y_test, predicted))
Path("models").mkdir(exist_ok=True)
joblib.dump(candidates[best.name], "models/classifier.joblib")