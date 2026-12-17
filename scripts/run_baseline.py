import csv
import time
from pathlib import Path

import yaml
from dotenv import load_dotenv

from autopilot.client import send_request
from autopilot.registry import load_registry

load_dotenv()

prompts = yaml.safe_load(
    Path("data/baseline_prompts.yaml").read_text(encoding="utf-8")
)["prompts"]

rows = []
for name, config in load_registry().items():
    for prompt in prompts:
        try:
            result = send_request(prompt, config)
            rows.append({"model": name, "prompt": prompt, **result.model_dump()})
            print(name, f"{result.latency_s:.2f}s", f"${result.cost_usd:.6f}")
        except Exception as error:  # noqa: BLE001 - one failure shouldn't stop the run
            print(name, "FAILED:", error)
        time.sleep(3)  # stay under free-tier rate limits

Path("results").mkdir(exist_ok=True)
with open("results/baseline.csv", "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
print(f"Saved {len(rows)} rows")