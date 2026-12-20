import unittest

import torch
from torch import nn

from rei_wam.grid import coordinates
from rei_wam.model import future_targets, visual_mae


class HorizonTests(unittest.TestCase):
    def test_positions(self):
        time, row, col = coordinates()
        for axis in (time, row, col):
            torch.testing.assert_close(axis[:200], axis[200:400])
        self.assertEqual(time[400:800:100].tolist(), [2, 3, 4, 5])
        self.assertEqual(time[800::25].tolist(), [9, 17, 33])
        self.assertEqual(col[800:805].tolist(), [0.5, 2.5, 4.5, 6.5, 8.5])

    def test_no_cross_episode_labels(self):
        seen = []

        class Encoder(nn.Module):
            def forward(self, x):
                values = (x[:, 0, :, 0, 0] * 0.229 + 0.485) * 255
                seen.extend(values.round().long().tolist())
                return torch.zeros(len(x), 100, 768)

        rgb = torch.arange(1, 65, dtype=torch.uint8).view(1, 64, 1, 1, 1)
        rgb = rgb.expand(3, -1, 160, 160, 3)
        labels, valid = future_targets(Encoder(), rgb, [8, 31, 64])
        self.assertEqual(valid.sum(1).tolist(), [0, 1, 3])
        self.assertEqual(seen[:12], [[1, 2], [3, 4], [5, 6], [7, 8]] * 3)
        self.assertEqual(seen[12:], [[15, 16], [15, 16], [31, 32], [63, 64]])
        pred = torch.ones_like(labels, requires_grad=True)
        loss = visual_mae(pred, (labels, valid))
        self.assertEqual(loss.item(), 1)
        loss.backward()
        counts = pred.grad.ne(0).any(-1).sum(1)
        self.assertEqual(counts.tolist(), [400, 425, 475])
        with self.assertRaises(ValueError):
            future_targets(Encoder(), rgb, [7, 31, 64])
