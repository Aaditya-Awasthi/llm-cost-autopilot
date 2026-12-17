from collections import Counter
from pathlib import Path

from autopilot.dataset import load_dataset

rows = load_dataset(Path("data/labeled_prompts.csv"))
print("total:", len(rows))
print("per tier:", sorted(Counter(row.tier for row in rows).items()))
print("duplicates:", len(rows) - len({row.prompt.lower() for row in rows}))