"""One text prefix per V-JEPA block. Only the video stream gets updated."""

import torch
from torch import nn
from torch.nn import functional as F

from .grid import OBS, coordinates


def text_heads(kv, dtype):
    """Expand two InternVL KV heads to twelve. K already contains text RoPE."""
    k, v = kv.detach().to(dtype).unbind(1)
    # [real_0 ... real_31, imag_0 ... imag_31] -> interleaved pairs
    k = k.unflatten(-1, (2, 32)).transpose(-2, -1).flatten(-2)
    return k.repeat_interleave(6, dim=1), v.repeat_interleave(6, dim=1)


def rotary_grid(attention):
    """Apply V-JEPA rotations at the actual tubelet times and patch centers."""
    t, y, x = coordinates()
    size = attention.pretrained_grid_size - 1
    positions = (t, y * size / 9, x * size / 9)
    widths = (attention.d_dim, attention.h_dim, attention.w_dim)
    angles = []
    for pos, width in zip(positions, widths):
        freq = 10000 ** (-torch.arange(width // 2).float() / (width // 2))
        angles.append((pos[:, None] * freq).repeat_interleave(2, dim=-1))
    theta = torch.cat(angles, dim=-1)
    return theta.cos(), theta.sin()


def rotate(x, rotation):
    cos, sin = (a.to(x.dtype) for a in rotation)
    d = cos.shape[-1]
    first, second = x[..., :d].unflatten(-1, (-1, 2)).unbind(-1)
    ortho = torch.stack((-second, first), dim=-1).flatten(-2)
    return torch.cat((x[..., :d] * cos + ortho * sin, x[..., d:]), dim=-1)


class QKVLoRA(nn.Module):
    def __init__(self, base, rank=16, alpha=32):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + self.scale * self.up(self.down(x))


class JoinedAttention(nn.Module):
    def __init__(self, native):
        super().__init__()
        self.qkv = QKVLoRA(native.qkv)
        self.proj = native.proj
        self.proj_drop = native.proj_drop

    def forward(self, x, kv, mask, rotation):
        q, k, v = self.qkv(x).unflatten(-1, (3, 12, 64)).permute(2, 0, 3, 1, 4)
        q, k = rotate(q, rotation), rotate(k, rotation)
        text_k, text_v = text_heads(kv, k.dtype)
        keys = torch.cat((text_k, k), dim=2)
        values = torch.cat((text_v, v), dim=2)
        valid = F.pad(mask, (0, x.size(1)), value=True)[:, None, None, :]

        # Observations see text and observations. Future queries see the full grid.
        end = mask.size(1) + OBS
        observed = F.scaled_dot_product_attention(
            q[:, :, :OBS], keys[:, :, :end], values[:, :, :end], valid[..., :end]
        )
        future = F.scaled_dot_product_attention(q[:, :, OBS:], keys, values, valid)
        y = torch.cat((observed, future), dim=2).transpose(1, 2).reshape_as(x)
        return self.proj_drop(self.proj(y))


class VideoBlock(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.norm1, self.norm2 = block.norm1, block.norm2
        self.attn = JoinedAttention(block.attn)
        self.drop_path, self.mlp = block.drop_path, block.mlp

    def forward(self, x, kv, mask, rotation):
        x = x + self.drop_path(self.attn(self.norm1(x), kv, mask, rotation))
        return x + self.drop_path(self.mlp(self.norm2(x)))
