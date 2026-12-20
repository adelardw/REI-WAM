"""Invariants for the fresh policy, prefix positions and far supervision."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from recipes.batches import Windows, far_indices
from recipes.protocol import BUDGETS
from rei_wam.forecast import Forecast, ForecastExpert, errors
from rei_wam.internvl import shift_keys


class MultiscaleTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(55)

    def test_scratch_lr_uses_all_updates(self):
        budget = BUDGETS["multiscale-scratch"]
        self.assertTrue(budget.multiscale)
        self.assertEqual((budget.steps, budget.warmup, budget.batch), (100000, 600, 24))
        peak = np.array([1e-4, 2.2e-4])
        np.testing.assert_allclose(budget.rates(1), peak / 600)
        np.testing.assert_allclose(budget.rates(600), peak)
        np.testing.assert_allclose(budget.rates(50300), peak * 0.55)
        np.testing.assert_allclose(budget.rates(100000), peak * 0.1)

    def test_constant_prefix_shift(self):
        keys = torch.randn(2, 12, 2, 6, 64)
        freq = 1e6 ** (-torch.arange(32) / 32)
        shifted = shift_keys(keys, -259, freq)
        torch.testing.assert_close(shift_keys(shifted, 259, freq), keys)
        self.assertFalse(torch.allclose(shifted, keys))

    @torch.no_grad()
    def test_both_scales_ignore_command_values(self):
        base, expanded = Forecast().eval(), Forecast(True).eval()
        expanded.load_state_dict(base.state_dict())
        obs = torch.randn(2, 2, 200, 768)
        state = torch.randn(2, 4, 8)
        x = torch.randn(2, 8, 7)
        t = torch.tensor([0.2, 0.7])
        h = expanded.prepare(obs, state)
        p = base.prepare(obs, state)
        torch.testing.assert_close(h[:, :400], p)
        z, f = expanded(h, x, t)
        self.assertEqual(f.shape, (2, 3, 25, 768))
        torch.testing.assert_close(base(p, x, t), z)
        other = x.clone()
        other[:, 6:] += 1
        z1, f1 = expanded(h, other, t)
        torch.testing.assert_close(z, z1, rtol=0, atol=0)
        torch.testing.assert_close(f, f1, rtol=0, atol=0)
        torch.testing.assert_close(expanded(h, x, t * 0), expanded(h, other, t * 0))

    def test_gate_opens_without_changing_parent_policy(self):
        e = ForecastExpert(True).eval()
        x, s, t = torch.randn(1, 8, 7), torch.randn(1, 4, 8), torch.rand(1)
        z, f = (
            torch.randn(1, 4, 100, 768),
            torch.randn(1, 3, 25, 768, requires_grad=True),
        )
        a = e(x, t, (z, f), s)
        torch.testing.assert_close(a, e(x, t, z, s))
        a.square().mean().backward()
        self.assertGreater(abs(e.far_gate.grad.item()), 0)
        with torch.no_grad():
            e.far_gate.fill_(0.25)
        b = e(x, t, (z, f), s)
        self.assertFalse(torch.allclose(a, b))
        self.assertGreater(torch.autograd.grad(b.sum(), f)[0].abs().sum(), 0)

    def test_episode_and_loss_masks(self):
        starts = np.repeat([0, 24], [24, 80])
        ids, valid = far_indices(starts, 7)
        np.testing.assert_array_equal(ids, [[22, 23]])
        np.testing.assert_array_equal(valid, [True, False, False])
        self.assertEqual(far_indices(starts, 94)[0].shape, (0, 2))
        n = torch.zeros(2, 4, 100, 768)
        f = torch.ones(2, 3, 25, 768, requires_grad=True)
        mask = torch.tensor([valid.tolist(), [False] * 3])
        vis = errors((n, f), (n, f.detach() * 0, mask))
        torch.testing.assert_close(vis, torch.tensor([[0.2, 0], [0, 0]]))
        vis.sum().backward()
        self.assertEqual(f.grad[~mask].abs().sum().item(), 0)

    def test_mixed_batch_uses_only_current_images(self):
        class Reader:
            def prefill(self, labels, rgb):
                self.seen = rgb
                return rgb, rgb

        reader = Reader()
        d = SimpleNamespace(names=["a", "b"], task=np.arange(26) % 2)
        data = SimpleNamespace(
            reader=reader,
            train=[d],
            frames=[(np.arange(26), None)],
            rows=np.stack((np.zeros(26, int), np.arange(26)), 1),
            pairs=np.array([[24, 25]]),
        )
        rows = np.arange(24)
        noise, t = torch.randn(24, 8, 7), torch.rand(24)
        pics = Windows.plan(data, rows, noise, t, 50004)
        self.assertEqual(len(pics), 3)
        self.assertTrue(all(i < 22 for i in pics))
        np.testing.assert_array_equal(reader.seen, list(pics))
        np.testing.assert_array_equal(rows[-2:], [24, 25])
        torch.testing.assert_close(noise[-1], noise[-2])
        torch.testing.assert_close(t[-1], t[-2])
