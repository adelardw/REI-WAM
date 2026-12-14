"""Decode four spatial feature maps from text-conditioned video and robot states."""

import torch
from torch import nn


def position(index, width):
    """Fixed sinusoidal features, one row per index."""
    frequencies = 10000 ** (-torch.arange(0, width, 2).float() / width)
    phase = index[:, None] * frequencies
    return torch.cat((phase.sin(), phase.cos()), dim=-1)


def patch_positions():
    # Two observed frame pairs followed by four future pairs, in raster order.
    grid = torch.meshgrid(
        torch.arange(6), torch.arange(10), torch.arange(10), indexing="ij"
    )
    return torch.cat([position(axis.flatten(), 128) for axis in grid], dim=-1)


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.obs = nn.Linear(768, 384)
        self.robot = nn.Linear(8, 384)
        self.query = nn.Parameter(torch.randn(1, 1, 384) * 0.02)
        self.register_buffer("positions", patch_positions(), persistent=False)
        self.register_buffer(
            "state_time", position(torch.arange(4), 384), persistent=False
        )
        self.blocks = nn.ModuleList(
            nn.TransformerDecoderLayer(
                384,
                8,
                1536,
                dropout=0.0,
                activation="gelu",
                norm_first=True,
                batch_first=True,
            )
            for _ in range(2)
        )
        self.norm = nn.LayerNorm(384)
        self.out = nn.Linear(384, 768)

    def forward(self, obs, states):
        observed = self.obs(obs) + self.positions[:200]
        history = self.robot(states) + self.state_time
        memory = torch.cat((observed, history), dim=1)
        future = (self.query + self.positions[200:]).expand(len(obs), -1, -1)
        for block in self.blocks:
            future = block(future, memory)
        return self.out(self.norm(future)).reshape(len(obs), 4, 100, 768)
