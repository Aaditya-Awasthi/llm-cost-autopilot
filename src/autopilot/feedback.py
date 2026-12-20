from pathlib import Path

import pandas as pd

from autopilot.db import Database

FEEDBACK_PATH = Path("data/feedback_prompts.csv")
MAX_TIER = 3


def export_failures(db: Database, path: Path, known_prompts: set[str]) -> int:
    """Append new routing failures to the feedback CSV; return how many were added."""
    existing = pd.read_csv(path).to_dict("records") if path.exists() else []
    seen = {row["prompt"].lower() for row in existing} | known_prompts

    new_rows = []
    for failure in db.fetch_failures():
        key = failure["prompt"].lower()
        if key in seen:
            continue
        seen.add(key)
        new_rows.append(
            {"prompt": failure["prompt"], "tier": min(failure["tier"] + 1, MAX_TIER)}
        )

    if new_rows:
        pd.DataFrame(existing + new_rows).to_csv(path, index=False)
    return len(new_rows)