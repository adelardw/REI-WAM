import unittest
from types import SimpleNamespace

import numpy as np
import torch

from recipes.data import Windows, far_indices
from recipes.train import sample
from rei_wam import future_targets


class RecipeTest(unittest.TestCase):
    def test_pairs_stay_adjacent(self):
        data = SimpleNamespace(rows=np.arange(100), pairs=np.array([[12, 14], [21, 33]]))
        ids = sample(data, 25)
        np.testing.assert_array_equal(ids, sample(data, 25))
        self.assertEqual(len(ids), 24)
        for pair in ids[18:].reshape(3, 2):
            self.assertIn(pair.tolist(), data.pairs.tolist())

    def test_future_never_crosses_episode(self):
        starts = np.repeat([0, 40], 40)
        pairs, valid = far_indices(starts, 8)
        np.testing.assert_array_equal(valid, [True, False, False])
        np.testing.assert_array_equal(pairs, [[23, 24]])

    def test_streamed_labels_match_reference(self):
        class Encoder(torch.nn.Module):
            def forward(self, x):
                return x.permute(0, 2, 1, 3, 4).reshape(len(x), 100, -1)[:, :, :768]

        class Episode:
            start = np.zeros(70, dtype=int)
            task = np.zeros(70, dtype=int)
            names = ["test"]
            state = np.zeros((70, 8), dtype=np.float32)
            action = np.arange(490, dtype=np.float32).reshape(70, 7)

            def indices(self, centers):
                return centers[:, None] + np.arange(-3, 1), centers[:, None] + np.arange(1, 9)

        rgb = np.random.default_rng(42).integers(256, size=(70, 160, 160, 3), dtype=np.uint8)
        data = Windows.__new__(Windows)
        data.device = "cpu"
        data.rows = [(0, 4), (0, 48)]
        data.train = [Episode()]
        data.frames = [(rgb, rgb)]
        data.stats = dict(state_mean=0., action_mean=0., state_std=1., action_std=1.)
        data.index = {"test": 0}
        data.text = torch.ones(1), torch.ones(1)
        enc = Encoder()
        frames, _, _, targets, actions = data.get([0, 1], enc)
        torch.testing.assert_close(frames[0, 0], torch.from_numpy(rgb[1:5]))
        torch.testing.assert_close(actions[0], torch.from_numpy(Episode.action[4:12]))
        clip = torch.zeros(2, 64, 160, 160, 3, dtype=torch.uint8)
        clip[0] = torch.from_numpy(rgb[5:69])
        clip[1, :21] = torch.from_numpy(rgb[49:])
        torch.testing.assert_close(targets, future_targets(enc, clip, [64, 21]))
