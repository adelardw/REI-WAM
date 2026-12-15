"""Small CPU checks. No external weights or network access."""

import unittest
from types import SimpleNamespace

import torch
from torch import nn

from rei_wam import ReiWAM
from rei_wam.action import ActionDiT
from rei_wam.video import JoinedAttention, text_heads


class PolicyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.mask = torch.tensor([[True, False]])
        self.kv = torch.randn(1, 12, 2, 2, 2, 64)

    def test_key_layout_and_value_replication(self):
        k, v = text_heads(self.kv[:, 0], torch.float32)
        torch.testing.assert_close(k[:, 0, :, ::2], self.kv[:, 0, 0, 0, :, :32])
        torch.testing.assert_close(k[:, 5, :, 1::2], self.kv[:, 0, 0, 0, :, 32:])
        torch.testing.assert_close(v[:, 6], self.kv[:, 0, 1, 1])

    @torch.no_grad()
    def test_video_mask(self):
        native = SimpleNamespace(
            qkv=nn.Linear(768, 2304), proj=nn.Identity(), proj_drop=nn.Identity()
        )
        attn = JoinedAttention(native)
        x = torch.randn(1, 200, 768)
        kv = self.kv[:, 0]
        rotation = torch.ones(200, 60), torch.zeros(200, 60)
        out = attn(x, kv, self.mask, rotation)
        kv[..., 1, :] += 500
        torch.testing.assert_close(out, attn(x, kv, self.mask, rotation))
        kv[..., 0, :] += 10
        self.assertFalse(torch.allclose(out, attn(x, kv, self.mask, rotation)))

    def test_future_grid_and_state(self):
        from rei_wam.predictor import Predictor

        decoder = Predictor().eval()
        self.assertEqual(len(torch.unique(decoder.positions, dim=0)), 600)
        obs = torch.randn(1, 200, 768, requires_grad=True)
        states = torch.randn(1, 4, 8, requires_grad=True)
        z = decoder(obs, states)
        self.assertEqual(z.shape, (1, 4, 100, 768))
        self.assertFalse(torch.allclose(z[:, 0], z[:, 1]))
        z.square().mean().backward()
        self.assertTrue((states.grad.norm(dim=-1) > 0).all())
        self.assertTrue((obs.grad.norm(dim=-1) > 0).all())

    def test_action_visibility_and_gradient(self):
        dit = ActionDiT()
        self.assertEqual(sum(p.numel() for p in dit.parameters()), 3_110_407)
        local, global_block = dit.blocks
        for i, mask in enumerate(local.cross.visible):
            self.assertEqual(mask.sum(), 300)
            self.assertTrue(mask[:200].all())
            self.assertTrue(mask[200:].reshape(4, 100)[i // 2].all())
        self.assertTrue(global_block.cross.visible.all())
        z = torch.randn(1, 4, 100, 768, requires_grad=True)
        obs = torch.randn(1, 200, 768, requires_grad=True)
        states = torch.randn(1, 4, 8, requires_grad=True)
        x = torch.randn(1, 8, 7)
        time = torch.tensor([0.3])
        v = dit(x, time, dit.context(obs, z, (self.kv, self.mask), states))
        self.kv = self.kv.clone()
        self.kv[..., 1, :] += 100
        torch.testing.assert_close(
            v, dit(x, time, dit.context(obs, z, (self.kv, self.mask), states))
        )
        v.square().mean().backward()
        self.assertTrue((z.grad.abs().sum((2, 3)) > 0).all())

        self.assertTrue((obs.grad.abs().sum(-1) > 0).all())
        self.assertTrue((states.grad.abs().sum(-1) > 0).all())

    def test_single_softmax(self):
        # Zero logits give a uniform distribution over exactly the visible keys.
        dit = ActionDiT()
        for block, count in zip(dit.blocks, (300, 600)):
            with torch.no_grad():
                block.cross.q_proj.weight.zero_()
                block.cross.out_proj.weight.copy_(torch.eye(256, 768))
            z = torch.ones(1, 12, 600, 64)
            z[:, :, :200] *= 2
            tk = torch.zeros(1, 12, 2, 64)
            out = block.cross(torch.zeros(1, 8, 256), z, (tk, tk, self.mask))
            torch.testing.assert_close(
                out, torch.full_like(out, (count + 200) / (count + 1))
            )

    def test_flow_direction(self):
        a, noise = torch.randn(2, 8, 7), torch.randn(2, 8, 7)
        x, target = ReiWAM.apply_noise(a, noise, torch.tensor([0.0, 1.0]))
        torch.testing.assert_close(x[0], noise[0])
        torch.testing.assert_close(x[1], a[1])
        torch.testing.assert_close(noise + target, a)
