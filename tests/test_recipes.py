"""Protocol and gradient invariants. No GPU, simulator or dataset downloads."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from test_policy import fake_encoder

from recipes.data import SUITES, Episodes
from recipes.evaluate import key, report, trials
from recipes.integrity import bind_run, check_weights, digest, read_trials, write_json
from recipes.protocol import BUDGETS, PROTOCOLS
from recipes.train import draw_time, sample_rows
from rei_wam import ForecastPolicy
from rei_wam.forecast import Forecast


class ForecastTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(197)
        self.x = torch.randn(2, 8, 7)
        self.h = torch.randn(2, 400, 384)

    @torch.no_grad()
    def test_prefix_and_gate(self):
        p = Forecast().eval()
        z0 = p(self.h, self.x, torch.zeros(2))
        torch.testing.assert_close(
            z0, p(self.h, -self.x, torch.zeros(2)), rtol=0, atol=0
        )
        t = torch.tensor([0.137, 0.731])
        z = p(self.h, self.x, t)
        self.assertEqual(z.shape, (2, 4, 100, 768))
        for end in (2, 4, 6):
            changed = self.x.clone()
            changed[:, end:] += 1
            other = p(self.h, changed, t)
            self.assertTrue(torch.equal(z[:, : end // 2], other[:, : end // 2]))
            self.assertFalse(torch.equal(z[:, end // 2 :], other[:, end // 2 :]))

    def test_forecast_is_only_visual_path(self):
        m = ForecastPolicy(fake_encoder())
        self.assertEqual(
            sum(p.numel() for p in m.parameters() if p.requires_grad), 10805383
        )
        obs = torch.randn(4, 200, 768)
        kv = torch.randn(2, 12, 2, 2, 3, 64)
        valid = torch.tensor([[True, True, False]] * 2)
        states = torch.randn(2, 4, 8)
        frames = torch.empty(2, 2, 4, 160, 160, 3, dtype=torch.uint8)
        target = torch.randn(2, 4, 100, 768, requires_grad=True)
        tau = torch.tensor([0.137, 0.731])
        noise = torch.randn_like(self.x)
        with patch.object(m, "observe", return_value=obs):
            h = m.prepare(frames, (kv, valid), states)
        with patch.object(m.expert, "forward", wraps=m.expert.forward) as call:
            a, v = m.losses(h, states, self.x, target, noise, tau, clean=1)
            self.assertEqual(call.call_count, 1)
            torch.testing.assert_close(
                call.call_args.args[0], noise.lerp(self.x, tau[:, None, None])
            )
        self.assertEqual(v.shape, (3, 2))
        with torch.no_grad():
            a2, v2 = m.losses(h, states, self.x, target + 4, noise, tau)
            torch.testing.assert_close(a, a2)
            self.assertFalse(torch.equal(v[:2], v2))
        with self.assertRaises(ValueError):
            m.losses(h, states, self.x, target, noise, torch.ones(2))
        v.mean().backward(retain_graph=True)
        self.assertIsNone(target.grad)
        self.assertTrue(all(p.grad is None for p in m.expert.parameters()))
        m.zero_grad(set_to_none=True)
        a.mean().backward()
        for block in m.blocks:
            self.assertGreater(block.attn.qkv.up.weight.grad.norm(), 0)
        for p in [
            m.predictor.wrist,
            m.predictor.read.in_proj_weight,
            m.expert.kv.weight,
        ]:
            self.assertGreater(p.grad.norm(), 0)

    @torch.no_grad()
    def test_sampling_and_masks(self):
        m = ForecastPolicy(fake_encoder()).eval()
        local, full = m.expert.blocks
        self.assertTrue(full.cross.visible.all())
        for i, row in enumerate(local.cross.visible):
            self.assertEqual(row.sum().item(), 100)
            self.assertTrue(row.view(4, 100)[i // 2].all())
        with (
            patch.object(m, "prepare", return_value=self.h) as prepare,
            patch.object(m.predictor, "forward", wraps=m.predictor.forward) as forward,
        ):
            out = m.sample(None, None, torch.randn(2, 4, 8), self.x)
            self.assertTrue(torch.isfinite(out).all())
            self.assertEqual(prepare.call_count, 1)
            self.assertEqual(forward.call_count, 5)
            np.testing.assert_allclose(
                [float(c.args[2][0]) for c in forward.call_args_list], np.arange(5) / 5
            )


class ProtocolTests(unittest.TestCase):
    def test_windows(self):
        d = Episodes.__new__(Episodes)
        d.start = np.repeat([0, 10], 10)
        obs, future = d.indices(np.array([1, 10]))
        np.testing.assert_array_equal(obs, [[0, 0, 0, 1], [10] * 4])
        np.testing.assert_array_equal(future[:, 0], [2, 11])
        np.testing.assert_array_equal(future[:, -1], [9, 18])
        with self.assertRaises(ValueError):
            d.indices(np.array([2]))

    def test_schedules(self):
        for b in BUDGETS.values():
            self.assertEqual(b.batch % 4, 0)
            self.assertEqual(b.rates(b.warmup), (b.lora_lr, b.head_lr))
            step = 27
            np.testing.assert_array_equal(
                sample_rows(10000, b.batch, step), sample_rows(10000, b.batch, step)
            )
            self.assertLessEqual(b.rates(b.steps)[0], b.lora_lr)
        self.assertEqual(PROTOCOLS["openpi"].limits, (220, 280, 300, 520))
        self.assertEqual(PROTOCOLS["oft"].execute, 8)
        self.assertEqual(PROTOCOLS["smolvla"].trials, 10)

    def test_all_official_trials(self):
        grid = [
            dict(**r, limit=PROTOCOLS["openpi"].horizon(s))
            for s in SUITES
            for r in trials(s, list(map(str, range(10))), "openpi")
        ]
        self.assertEqual(len({r["seed"] for r in grid}), 2000)
        expected = {key(r): r for r in grid}
        rows = [
            dict(**r, success=r["index"] < 15, steps=1, initial="abc") for r in grid
        ]
        self.assertAlmostEqual(report(rows, expected)["four_suite_mean"], 0.30)
        for bad in [
            rows[:-1],
            rows + [rows[0]],
            [{**rows[0], "prompt": "wrong"}] + rows[1:],
        ]:
            with self.assertRaises(ValueError):
                report(bad, expected)

    def test_paired_prompts(self):
        import json
        from pathlib import Path

        names = [
            r["original"]
            for r in json.loads(
                (Path(__file__).parents[1] / "benchmark/prompts.json").read_text()
            )
        ]
        grid = [dict(**r, limit=220) for r in trials(SUITES[0], names, "language")]
        expected = {key(r): r for r in grid}
        self.assertEqual(len(grid), 480)
        self.assertEqual(len({r["seed"] for r in grid}), 160)
        rows = [dict(**r, initial="abc", success=True, steps=1) for r in grid]
        self.assertEqual(report(rows, expected)["all_wordings"], 1.0)
        rows[1]["initial"] = "xyz"
        with self.assertRaises(ValueError):
            report(rows, expected)


class IntegrityTests(unittest.TestCase):
    def test_resume_and_model_integrity(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)
            bind_run(path, {"budget": "rei"})
            bind_run(path, {"budget": "rei"})
            with self.assertRaises(ValueError):
                bind_run(path, {"budget": "openpi05"})
            write_json(path / "config.json", {"micro": 4})
            model = path / "model-10000.pt"
            model.write_bytes(b"saved weights")
            write_json(
                path / "validation-10000.json",
                {
                    "step": 10000,
                    "event": "validation",
                    "sha256": digest(model),
                    "config": digest(path / "config.json"),
                },
            )
            self.assertEqual(check_weights(path, 10000), digest(model))
            model.write_bytes(b"other weights")
            with self.assertRaises(ValueError):
                check_weights(path, 10000)

    def test_recover_interrupted_trial(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "dev.jsonl"
            path.write_bytes(b'{"step":1}\n{"step":')
            self.assertEqual(read_trials(path), [{"step": 1}])
            self.assertEqual(path.read_bytes(), b'{"step":1}\n')
            self.assertEqual(path.with_suffix(".partial").read_bytes(), b'{"step":')

    def test_flow_time_direction(self):
        for name, budget in BUDGETS.items():
            gen = torch.Generator().manual_seed(7)
            times = torch.cat([draw_time(budget, gen) for _ in range(512)])
            self.assertTrue(((times >= 0) & (times < 1)).all())
            self.assertAlmostEqual(
                times.mean().item(),
                0.4 if name in {"smolvla", "openpi05", "vjepa-policy"} else 0.5,
                delta=0.015,
            )


if __name__ == "__main__":
    unittest.main()
