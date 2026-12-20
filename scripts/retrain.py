import shutil
from pathlib import Path

import joblib

from autopilot.comparison import split
from autopilot.dataset import load_dataset
from autopilot.db import Database
from autopilot.feedback import FEEDBACK_PATH, export_failures
from autopilot.pipelines import build_candidates

MODEL_PATH = Path("models/classifier.joblib")

main_rows = load_dataset(Path("data/labeled_prompts.csv"))
prompts = [row.prompt for row in main_rows]
tiers = [row.tier for row in main_rows]

added = export_failures(Database(), FEEDBACK_PATH, {p.lower() for p in prompts})
print("new feedback rows:", added)

if not FEEDBACK_PATH.exists():
    raise SystemExit("No routing failures yet, nothing to retrain on.")

# Same split as before: the test set never contains feedback rows.
x_train, x_test, y_train, y_test = split(prompts, tiers)
feedback = load_dataset(FEEDBACK_PATH)
x_new = x_train + [row.prompt for row in feedback]
y_new = y_train + [row.tier for row in feedback]

current = joblib.load(MODEL_PATH)
candidate = build_candidates()["forest"].fit(x_new, y_new)

old_accuracy = current.score(x_test, y_test)
new_accuracy = candidate.score(x_test, y_test)
print(f"current {old_accuracy:.3f} | retrained {new_accuracy:.3f}")

if new_accuracy >= old_accuracy:
    shutil.copy(MODEL_PATH, MODEL_PATH.with_name("classifier.previous.joblib"))
    joblib.dump(candidate, MODEL_PATH)
    print("promoted the retrained model (old one kept as classifier.previous.joblib)")
else:
    print("kept the current model")