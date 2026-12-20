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
        x = torch.randn(1, 875, 768)
        kv = self.kv[:, 0]
        rotation = torch.ones(875, 60), torch.zeros(875, 60)
        out = attn(x, kv, self.mask, rotation)
        kv[..., 1, :] += 500
        torch.testing.assert_close(out, attn(x, kv, self.mask, rotation))
        x[:, 400:] += 10
        changed = attn(x, kv, self.mask, rotation)
        torch.testing.assert_close(out[:, :400], changed[:, :400])
        self.assertFalse(torch.allclose(out[:, 400:], changed[:, 400:]))

    def test_action_visibility_and_gradient(self):
        dit = ActionDiT().eval()
        self.assertEqual(sum(p.numel() for p in dit.parameters()), 4_291_591)
        local, global_block = dit.blocks
        for i, mask in enumerate(local.cross.visible):
            self.assertEqual(mask.sum(), 500)
            self.assertTrue(mask[:400].all())
            self.assertTrue(mask[400:800].reshape(4, 100)[i // 2].all())
        self.assertTrue(global_block.cross.visible.all())
        z = torch.randn(1, 475, 768, requires_grad=True)
        obs = torch.randn(1, 400, 768, requires_grad=True)
        states = torch.randn(1, 4, 8, requires_grad=True)
        x = torch.randn(1, 8, 7)
        time = torch.tensor([0.3])
        visual, history = dit.context(obs, z, states)
        self.assertEqual(history.shape, (1, 4, 256))
        normalized = dit.visual_norm(torch.cat((obs, z), dim=1))
        for heads, weight in zip(visual, dit.visual_kv.weight.chunk(2), strict=True):
            self.assertEqual(heads.shape, (1, 12, 875, 64))
            torch.testing.assert_close(
                heads.transpose(1, 2).flatten(2), normalized @ weight.T
            )
        v = dit(x, time, (visual, history))
        v.square().mean().backward()
        self.assertTrue((z.grad.abs().sum(-1) > 0).all())

        self.assertTrue((obs.grad.abs().sum(-1) > 0).all())
        self.assertTrue((states.grad.abs().sum(-1) > 0).all())

    def test_single_softmax(self):
        # Zero logits give a uniform distribution over exactly the visible keys.
        dit = ActionDiT().eval()
        for block, count in zip(dit.blocks, (500, 875)):
            with torch.no_grad():
                block.cross.q_proj.weight.zero_()
                block.cross.out_proj.weight.copy_(torch.eye(256, 768))
            z = torch.ones(1, 12, 875, 64)
            z[:, :, :400] *= 2
            out = block.cross(torch.zeros(1, 8, 256), (torch.zeros_like(z), z))
            torch.testing.assert_close(
                out, torch.full_like(out, (count + 400) / count)
            )

    def test_flow_direction(self):
        a, noise = torch.randn(2, 8, 7), torch.randn(2, 8, 7)
        x, target = ReiWAM.apply_noise(a, noise, torch.tensor([0.0, 1.0]))
        torch.testing.assert_close(x[0], noise[0])
        torch.testing.assert_close(x[1], a[1])
        torch.testing.assert_close(noise + target, a)
