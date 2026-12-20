"""A flow field over an eight-action chunk."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .video import text_heads
from .grid import OBS, NEAR, TOTAL


ATTENTION_DROPOUT = 0.05
FFN_DROPOUT = 0.02


class AdaLN(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.affine = nn.Linear(width, 2 * width)

    def forward(self, x, time):
        shift, scale = self.affine(time).unsqueeze(1).chunk(2, dim=-1)
        return self.norm(x) * (1 + scale) + shift


class SplitZAttention(nn.Module):
    """Each head reads 64 channels of Z directly as both visual K and V."""

    def __init__(self, width, local):
        super().__init__()
        self.q_proj = nn.Linear(width, 768, bias=False)
        self.out_proj = nn.Linear(768, width, bias=False)
        visible = torch.ones(8, TOTAL, dtype=torch.bool)
        if local:
            visible[:, OBS:] = False
            pair = torch.arange(8)[:, None] // 2
            visible[:, OBS:OBS + NEAR] = pair == torch.arange(NEAR)[None, :] // 100
        self.register_buffer("visible", visible, persistent=False)

    def forward(self, query, z, text):
        text_k, text_v, valid = text
        q = self.q_proj(query).unflatten(-1, (12, 64)).transpose(1, 2)
        k = torch.cat((text_k, z), dim=2)
        v = torch.cat((text_v, z), dim=2)
        text_mask = valid[:, None, :].expand(-1, 8, -1)
        visual_mask = self.visible.expand(len(z), -1, -1)
        mask = torch.cat((text_mask, visual_mask), dim=-1)[:, None]
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask,
            dropout_p=ATTENTION_DROPOUT if self.training else 0.0,
        )
        return self.out_proj(y.transpose(1, 2).flatten(2))


class ActionBlock(nn.Module):
    def __init__(self, width, local):
        super().__init__()
        self.before_self = AdaLN(width)
        self.before_cross = AdaLN(width)
        self.before_ff = AdaLN(width)
        self.self_attn = nn.MultiheadAttention(width, 8, dropout=ATTENTION_DROPOUT, batch_first=True)
        self.cross = SplitZAttention(width, local)
        # Preserve parameter names ff.0 and ff.2 for existing checkpoints.
        self.ff = nn.Sequential(
            nn.Linear(width, 3 * width),
            nn.Sequential(nn.GELU(), nn.Dropout(FFN_DROPOUT)),
            nn.Linear(3 * width, width),
        )

    def forward(self, x, time, z, text, history):
        q = self.before_self(x, time)
        # Only the action queries update. All four state tokens remain read-only.
        memory = torch.cat((history, q), dim=1)
        x = x + self.self_attn(q, memory, memory, need_weights=False)[0]
        x = x + self.cross(self.before_cross(x, time), z, text)
        return x + self.ff(self.before_ff(x, time))


class ActionDiT(nn.Module):
    def __init__(self, width=256):
        super().__init__()
        self.state_proj = nn.Linear(8, width)
        self.state_pos = nn.Parameter(torch.randn(1, 4, width) * 0.02)
        self.state_norm = nn.LayerNorm(width)
        self.noisy = nn.Linear(7, width)
        self.chunk = nn.Parameter(torch.randn(1, 8, width) * 0.02)
        self.register_buffer("freq", torch.exp(torch.linspace(0, math.log(1000), 24)))
        self.time = nn.Sequential(
            nn.Linear(48, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU()
        )
        self.blocks = nn.ModuleList(
            [
                ActionBlock(width, local=True),
                ActionBlock(width, local=False),
            ]
        )
        self.final_norm = AdaLN(width)
        self.out = nn.Linear(width, 7)

    def context(self, obs, future, prefix, states):
        """One visual memory shared across all Euler steps, ordered by frame pair."""
        batch = len(obs)
        if obs.shape != (batch, OBS, 768) or future.shape != (batch, TOTAL - OBS, 768):
            raise ValueError("Expected 400 observed and 475 predicted visual tokens")
        if states.shape != (batch, 4, 8):
            raise ValueError("Expected normalized robot history [B,4,8]")
        kv, mask = prefix
        z = torch.cat((obs, future), dim=1)
        visual = z.unflatten(-1, (12, 64)).transpose(1, 2)
        text = [(*text_heads(kv[:, i], z.dtype), mask) for i in (5, 11)]
        history = self.state_norm(self.state_proj(states) + self.state_pos)
        return visual, text, history

    def forward(self, noisy, tau, context):
        z, text, history = context
        angles = tau.reshape(len(noisy), 1) * self.freq
        time = self.time(torch.cat((angles.cos(), angles.sin()), dim=-1))
        x = self.noisy(noisy) + self.chunk
        for block, layer in zip(self.blocks, text):
            x = block(x, time, z, layer, history)
        return self.out(self.final_norm(x, time))
