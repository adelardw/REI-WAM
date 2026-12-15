"""Recompute the reported metrics from individual attempts."""

import csv
import hashlib
import json
import unittest
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/predictor"


class SpatialTests(unittest.TestCase):
    def test_development(self):
        config = json.loads((DATA / "config.json").read_text())
        self.assertEqual(
            config["split"],
            hashlib.sha256((DATA / "split.json").read_bytes()).hexdigest(),
        )
        with (DATA / "rollouts.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 250)
        reference = None
        stats = json.loads((DATA / "metrics.json").read_text())
        self.assertEqual([x["step"] for x in stats], list(range(10000, 50001, 10000)))
        for report in stats:
            trials = [r for r in rows if int(r["step"]) == report["step"]]
            self.assertEqual(len(trials), 50)
            self.assertAlmostEqual(
                report["loss"], report["video_mae"] + report["flow_mse"], places=6
            )
            cohort = {
                (int(r["task"]), int(r["seed"]), r["initial_rgb_sha256"])
                for r in trials
            }
            self.assertEqual(len(cohort), 50)
            if reference is not None:
                self.assertEqual(cohort, reference)
            reference = cohort
            for t in range(10):
                selected = [r for r in trials if int(r["task"]) == t]
                self.assertEqual(len(selected), 5)
                for r in selected:
                    self.assertEqual(
                        r["split"], "held_out" if t in (3, 8) else "familiar"
                    )
            for split, n in [("familiar", 40), ("held_out", 10)]:
                group = [r for r in trials if r["split"] == split]
                self.assertEqual(len(group), report[split]["trials"])
                self.assertEqual(
                    sum(int(r["success"]) for r in group) / n,
                    report[split]["success_rate"],
                )

    def test_prompt_pairs(self):
        prompts = json.loads((ROOT / "benchmark/prompts.json").read_text())
        expected_digest = next(
            line.split()[0]
            for line in (DATA / "SHA256SUMS").read_text().splitlines()
            if "step-40000/" in line
        )
        with (DATA / "rollouts.csv").open() as f:
            dev = {r["initial_rgb_sha256"] for r in csv.DictReader(f)}
        trials = defaultdict(list)
        for line in (DATA / "prompts.jsonl").read_text().splitlines():
            r = json.loads(line)
            self.assertFalse(r["official"])
            self.assertEqual(r["sha256"], expected_digest)
            self.assertEqual(r["prompt"], prompts[r["task"]][r["variant"]])
            self.assertNotIn(r["initial_rgb"], dev)
            self.assertEqual(r["seed"], 8042517 + 100 * r["task"] + r["index"])
            self.assertIsInstance(r["success"], bool)
            trials[r["task"], r["index"]].append(r)
        self.assertEqual(set(trials), {(t, i) for t in range(10) for i in range(5)})
        self.assertEqual(len({rows[0]["initial_rgb"] for rows in trials.values()}), 50)
        for variant, expected in [("original", 30), ("short", 8), ("reordered", 9)]:
            group = [
                r for rows in trials.values() for r in rows if r["variant"] == variant
            ]
            self.assertEqual(sum(r["success"] for r in group), expected)
            self.assertFalse(any(r["success"] for r in group if r["task"] in (3, 8)))
        self.assertEqual(
            sum(all(r["success"] for r in rows) for rows in trials.values()), 4
        )
        for triple in trials.values():
            self.assertCountEqual(
                [r["variant"] for r in triple], ["original", "short", "reordered"]
            )
            self.assertEqual(len({r["initial_rgb"] for r in triple}), 1)
