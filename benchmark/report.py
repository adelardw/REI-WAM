"""Refuse incomplete, duplicated or mixed evaluation cohorts."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def summarize(out):
    weights = hashlib.sha256((out / "model-50000.pt").read_bytes()).hexdigest()
    rates = []
    per_task = []
    prompts = json.loads(Path(__file__).with_name("prompts.json").read_text())
    for seed in [7, 11, 19]:
        rows = read(out / f"official-{seed}.jsonl")
        keys = {(r["task"], r["index"]) for r in rows}
        assert len(rows) == 500 and keys == {
            (t, i) for t in range(10) for i in range(50)
        }
        for r in rows:
            assert r["seed"] == seed + 100 * r["task"] + r["index"]
            assert (
                r["official"] and r["sha256"] == weights and r["variant"] == "original"
            )
            assert r["prompt"] == prompts[r["task"]]["original"]
            assert 0 < r["steps"] <= 220
        rates.append(sum(r["success"] for r in rows) / 500)
        per_task.append(
            [sum(r["success"] for r in rows if r["task"] == t) for t in range(10)]
        )
    return {
        "sha256": weights,
        "seeds": [7, 11, 19],
        "trials_per_seed": 500,
        "successes_per_task": per_task,
        "rates": rates,
        "mean": float(np.mean(rates)),
        "se_over_evaluation_seeds": float(np.std(rates, ddof=1) / np.sqrt(3)),
    }


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    summary = summarize(directory)
    (directory / "official.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)
