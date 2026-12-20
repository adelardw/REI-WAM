import unittest
from unittest.mock import patch

import torch

from rei_wam.action import ActionDiT
from rei_wam.training import augment_rgb


class RegularizationTests(unittest.TestCase):
    def test_paired_augmentation(self):
        image = torch.tensor([33, 75, 182], dtype=torch.uint8)
        rgb = image.expand(24, 2, 4, 3, 5, 3).clone()
        before = torch.random.get_rng_state()
        y = augment_rgb(rgb, 13)
        torch.testing.assert_close(before, torch.random.get_rng_state())
        torch.testing.assert_close(rgb, image.expand_as(rgb))
        torch.testing.assert_close(y, y[:, :1, :1].expand_as(y))
        torch.testing.assert_close(y[18::2], y[19::2])
        torch.testing.assert_close(y, augment_rgb(rgb, 13))
        self.assertFalse(torch.equal(y, augment_rgb(rgb, 14)))
        self.assertTrue((y == rgb).flatten(1).all(1).any())
        self.assertFalse(torch.equal(y, rgb))

    def test_cross_dropout_only_in_train(self):
        block = ActionDiT().blocks[0]
        self.assertEqual(block.self_attn.dropout, 0.05)
        self.assertEqual(block.ff[1][1].p, 0.02)
        text = (torch.zeros(1,12,2,64), torch.zeros(1,12,2,64), torch.ones(1,2,dtype=torch.bool))
        args = (torch.randn(1,8,256), torch.randn(1,12,875,64), text)
        fn = torch.nn.functional.scaled_dot_product_attention
        with patch("torch.nn.functional.scaled_dot_product_attention", wraps=fn) as sdpa:
            block.cross.train()(*args)
            self.assertEqual(sdpa.call_args.kwargs["dropout_p"], 0.05)
            block.cross.eval()(*args)
            self.assertEqual(sdpa.call_args.kwargs["dropout_p"], 0.0)

    def test_prefill_and_cache(self):
        from rei_wam.training import prepare_inputs
        model = torch.nn.Identity()
        model.observe = lambda x: x
        rgb = torch.randint(256, (24, 2, 4, 3, 5, 3), dtype=torch.uint8)
        x, image = prepare_inputs(model, rgb, lambda x: x, 20, 1912, True)
        torch.testing.assert_close(x[:, 0, -1], image)
        self.assertFalse(torch.equal(image, rgb[:, 0, -1]))
        cache = torch.empty(24, 2, 200, 768)
        with self.assertRaises(ValueError):
            prepare_inputs(model, cache, None, 1, 1, True)
        self.assertIs(prepare_inputs(model, cache, None, 1, 1, False)[0], cache)

    def test_microbatch_weights_and_dropout(self):
        from rei_wam.training import train_step

        class Probe(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.action = torch.nn.Linear(1, 1)
                self.flags = []

            def forward(self, obs, prefix, states, targets, actions, *, noise, tau):
                self.flags.extend([self.action.training] * len(obs))
                return {"loss": obs.mean() + self.action.weight.sum() * 0}

        model = Probe()
        optimizer = torch.optim.SGD(model.parameters(), lr=0)
        samples = torch.arange(24, dtype=torch.float32)
        with patch.object(optimizer, "step"):
            loss = train_step(model, optimizer, 1, samples, (samples, samples),
                              samples, (samples, samples), samples, augment=False)
        self.assertAlmostEqual(loss, 11.5, places=5)
        self.assertEqual(model.flags, [True] * 18 + [False] * 6)
        self.assertTrue(model.action.training)
