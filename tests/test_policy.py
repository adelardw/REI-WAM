"""Small frozen stand-in for V-JEPA. No network or pretrained weights required."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from rei_wam import ReiWAM
from rei_wam.training import optimizer_for


def fake_encoder():
    # Share frozen projections to keep this CPU test small. LoRA stays per layer.
    attn = SimpleNamespace(
        qkv=nn.Linear(768, 2304),
        proj=nn.Identity(),
        proj_drop=nn.Identity(),
        pretrained_grid_size=16,
        d_dim=20,
        h_dim=20,
        w_dim=20,
        separate_positions=lambda i, h, w: (i // (h * w), i // w % h, i % w),
    )
    attn.qkv.requires_grad_(False)
    block = SimpleNamespace(
        attn=attn,
        norm1=nn.LayerNorm(768).requires_grad_(False),
        norm2=nn.Identity(),
        mlp=nn.Identity(),
        drop_path=nn.Identity(),
    )
    encoder = nn.Module()
    encoder.blocks = [block] * 12
    encoder.patch_embed = nn.Identity()
    encoder.video_mod_embed = nn.Parameter(torch.zeros(768))
    encoder.norms_block = nn.ModuleList([nn.LayerNorm(768)])
    return encoder


class JointPolicyTest(unittest.TestCase):
    @torch.no_grad()
    def test_instruction_reaches_actions_only_through_visual_maps(self):
        torch.manual_seed(19)
        policy = ReiWAM(fake_encoder()).eval()
        obs = torch.randn(1, 2, 200, 768)
        states = torch.randn(1, 4, 8)
        noise = torch.randn(1, 8, 7)
        kv = torch.randn(1, 12, 2, 2, 3, 64)
        mask = torch.ones(1, 3, dtype=torch.bool)
        first, second = (kv, mask), (-kv, mask)
        maps = policy.trajectory(obs, first, states)
        changed = policy.trajectory(obs, second, states)
        for a, b in zip(maps, changed):
            self.assertFalse(torch.allclose(a, b))

        with patch.object(policy, "trajectory", return_value=maps):
            a = policy.sample(obs, first, states, noise=noise, steps=1)
            b = policy.sample(obs, second, states, noise=noise, steps=1)
            torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_policy(self):
        torch.manual_seed(8)
        m = ReiWAM(fake_encoder())
        params = [p for p in m.parameters() if p.requires_grad]
        self.assertEqual(sum(p.numel() for p in params), 4_882_951)
        opt = optimizer_for(m)
        trained = [id(p) for g in opt.param_groups for p in g["params"]]
        self.assertCountEqual(trained, [id(p) for p in params])

        obs = torch.randn(1, 2, 200, 768)
        prefix = torch.randn(1, 12, 2, 2, 3, 64), torch.tensor([[True, True, False]])
        states = torch.randn(1, 4, 8)
        targets = torch.randn(1, 475, 768, requires_grad=True)
        actions = torch.randn(1, 8, 7)
        losses = m(obs, prefix, states, (targets, torch.ones(1, 3, dtype=torch.bool)), actions)
        flow, video = losses["flow_mse"], losses["video_mae"]
        torch.testing.assert_close(losses["loss"], flow + video)
        query = m.future_query
        for loss in (flow, video):
            grad = torch.autograd.grad(loss, query, retain_graph=True)[0]
            self.assertGreater(grad.norm(), 0)
        grad = torch.autograd.grad(flow, m.action.visual_kv.weight, retain_graph=True)[0]
        for part in grad.chunk(2):
            self.assertGreater(part.norm(), 0)
        losses["loss"].backward()
        self.assertIsNone(targets.grad)
        self.assertGreater(m.wrist.grad.norm(), 0)
        for block in m.blocks:
            self.assertGreater(block.attn.qkv.up.weight.grad.norm(), 0)
        for p in params:
            self.assertTrue(torch.isfinite(p.grad).all())

        m.eval()
        with patch.object(m, "trajectory", wraps=m.trajectory) as forecast:
            chunk = m.sample(obs, prefix, states, noise=actions)
            self.assertEqual(forecast.call_count, 1)
        m.train()
        torch.testing.assert_close(m.sample(obs, prefix, states, noise=actions), chunk)
        self.assertTrue(m.action.training)
        self.assertEqual(chunk.shape, (1, 8, 7))
        self.assertTrue(torch.isfinite(chunk).all())
        with self.assertRaises(ValueError):
            m.sample(obs, prefix, states[:, :3])
        m.restore(m.learned_state())
        with self.assertRaises(ValueError):
            m.restore({})
