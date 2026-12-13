import csv
import json
import unittest
from pathlib import Path


class ResultsTests(unittest.TestCase):
    def test_reported_counts(self):
        docs = Path(__file__).resolve().parents[1] / "docs"
        with (docs / "rollouts.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 40)
        self.assertEqual(len({(r["task"], r["initial_state"]) for r in rows}), 40)
        self.assertEqual(sum(r["success"] == "True" for r in rows), 5)
        self.assertEqual(sum(float(r["max_bowl_lift_cm"]) >= 5 for r in rows), 14)
        self.assertFalse({"3", "8"} & {r["task"] for r in rows})
        events = json.loads((docs / "validation.json").read_text())
        heldout = next(r for r in events if r["event"] == "development_rollout")
        self.assertEqual((heldout["step"], heldout["successes"], heldout["trials"]), (10000, 0, 4))
