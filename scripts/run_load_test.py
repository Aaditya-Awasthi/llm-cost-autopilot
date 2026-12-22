import argparse
import asyncio
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from autopilot.dataset import load_dataset
from autopilot.db import Database
from autopilot.registry import load_registry
from autopilot.router import load_router
from autopilot.service import Autopilot

PROMPTS_PATH = Path("data/load_test_prompts.csv")
MAX_CONSECUTIVE_FAILURES = 5


async def run(batch: int, sample_rate: float, pause: float) -> None:
    load_dotenv()
    db = Database()
    service = Autopilot(load_router(), load_registry(), db, sample_rate=sample_rate)

    training = {r.prompt.lower() for r in load_dataset(Path("data/labeled_prompts.csv"))}
    done = {prompt.lower() for prompt in db.fetch_all()["prompt"]}
    candidates = [
        prompt
        for prompt in pd.read_csv(PROMPTS_PATH)["prompt"]
        if prompt.lower() not in training | done
    ]
    todo = candidates[:batch]
    print(f"{len(done)} already logged, {len(candidates)} remaining, running {len(todo)}")

    failures = 0
    for index, prompt in enumerate(todo, start=1):
        try:
            request_id, response, decision = service.answer(prompt)
        except Exception as error:  # noqa: BLE001 - count failures and keep going
            failures += 1
            print(f"[{index}/{len(todo)}] FAILED: {str(error)[:120]}")
            if failures >= MAX_CONSECUTIVE_FAILURES:
                print("Too many failures in a row (probably a rate limit). Resume later.")
                return
            await asyncio.sleep(pause * 3)
            continue

        failures = 0
        note = ""
        if service.should_verify(decision):
            try:
                result = await service.check(request_id, prompt, response, decision)
                note = f", verified {result.score}/5"
            except Exception as error:  # noqa: BLE001 - the answer is already logged
                note = f", verification failed: {str(error)[:60]}"
        print(f"[{index}/{len(todo)}] {decision.chosen_model}{note}")
        await asyncio.sleep(pause)


parser = argparse.ArgumentParser()
parser.add_argument("--batch", type=int, default=50)
parser.add_argument("--sample-rate", type=float, default=0.05)
parser.add_argument("--pause", type=float, default=3.0)
args = parser.parse_args()
asyncio.run(run(args.batch, args.sample_rate, args.pause))