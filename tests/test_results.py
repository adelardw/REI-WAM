import csv
import json
import unittest
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs" / "archive"


class ResultsTests(unittest.TestCase):
    def test_matched_rollouts(self):
        with (DOCS / "rollouts.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 100)
        starts = {}
        for step, successes, lifts in [("9833", 5, 14), ("18489", 16, 28)]:
            trials = [r for r in rows if r["step"] == step]
            self.assertEqual(len(trials), 50)
            starts[step] = {
                (int(r["task"]), int(r["initial_state"])): (r["seed"], r["initial_rgb_sha256"])
                for r in trials
            }
            self.assertEqual(set(starts[step]), {(t, i) for t in range(10) for i in range(5)})
            for split, expected in [("familiar", (40, successes, lifts)), ("held-out", (10, 0, 0))]:
                group = [r for r in trials if r["split"] == split]
                for r in group:
                    self.assertEqual(r["task"] in {"3", "8"}, split == "held-out")
                self.assertEqual(
                    (
                        len(group),
                        sum(r["success"] == "True" for r in group),
                        sum(float(r["max_bowl_lift_cm"]) >= 5 for r in group),
                    ),
                    expected,
                )
        self.assertEqual(starts["9833"], starts["18489"])

    def test_local_and_scheduled_checks(self):
        events = json.loads((DOCS / "validation.json").read_text())
        heldout = next(r for r in events if r["event"] == "development_rollout")
        self.assertEqual((heldout["step"], heldout["successes"], heldout["trials"]), (10000, 0, 4))
        local = json.loads((DOCS / "validation-macos.json").read_text())
        for step, wins in [(10000, 76), (18489, 59)]:
            checks = [r for r in local if r["step"] == step]
            probe = next(r for r in checks if r["event"] == "text_probe")
            self.assertAlmostEqual(probe["xyz_win_rate"], wins / 162)
            scores = {r["cohort"]: r for r in checks if r["event"] == "validation"}
            self.assertEqual(
                {k: v["windows"] for k, v in scores.items()},
                {"spatial_unseen_tasks": 162, "reserved_goal": 64},
            )
            for score in scores.values():
                self.assertAlmostEqual(score["loss"], score["flow_mse"] + score["video_mae"])
