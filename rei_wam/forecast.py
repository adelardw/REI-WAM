"""An action-conditioned forecast, updated at every flow evaluation."""

import torch
from torch import nn
from torch.nn import functional as F

from .action import ActionDiT
from .model import ConditionedVideo
from .predictor import Predictor, position


class Forecast(Predictor):
    def __init__(self):
        super().__init__()
        self.wrist = nn.Parameter(torch.randn(1, 1, 384) * 0.02)
        self.command = nn.Linear(7, 384)
        self.time = nn.Linear(1, 384, bias=False)
        self.register_buffer("slots", position(torch.arange(8), 384), persistent=False)
        self.q_norm = nn.LayerNorm(384)
        self.kv_norm = nn.LayerNorm(384)
        self.read = nn.MultiheadAttention(384, 8, batch_first=True)
        # True blocks a command in MultiheadAttention. Map h reads commands 1..2h.
        blocked = torch.arange(8)[None, :] // 2 > torch.arange(400)[:, None] // 100
        self.register_buffer("blocked", blocked, persistent=False)

    def prepare(self, views, state):
        main, wrist = views.unbind(1)
        memory = torch.cat(
            (
                self.obs(main) + self.positions[:200],
                self.obs(wrist) + self.positions[:200] + self.wrist,
                self.robot(state) + self.state_time,
            ),
            dim=1,
        )
        h = (self.query + self.positions[200:]).expand(len(state), -1, -1)
        for block in self.blocks:
            h = block(h, memory)
        return h

    def forward(self, h, x, tau):
        t = tau.reshape(-1, 1, 1)
        kv = self.kv_norm(self.command(x) + self.slots + self.time(t))
        delta = self.read(
            self.q_norm(h), kv, kv, attn_mask=self.blocked, need_weights=False
        )[0]
        return self.out(self.norm(h + t * delta)).view(len(h), 4, 100, 768)


def heads(x):
    return x.unflatten(-1, (12, 64)).transpose(1, 2)


class ForecastExpert(ActionDiT):
    """Only forecast maps, noisy actions, time and state reach the expert."""

    def __init__(self):
        super().__init__()
        self.kv = nn.Linear(768, 1536, bias=False)
        # True permits a patch in scaled_dot_product_attention.
        local = torch.arange(8)[:, None] // 2 == torch.arange(400)[None, :] // 100
        for i, block in enumerate(self.blocks):
            block.cross.visible = local if i == 0 else torch.ones_like(local)

    def forward(self, x, tau, z, states):
        z = F.layer_norm(z.flatten(1, 2), (768,))
        k, v = map(heads, self.kv(z).chunk(2, dim=-1))
        history = self.state_norm(self.state_proj(states) + self.state_pos)
        angles = tau.view(-1, 1) * self.freq
        time = self.time(torch.cat([angles.cos(), angles.sin()], dim=-1))
        x = self.noisy(x) + self.chunk
        for block in self.blocks:
            q = block.before_self(x, time)
            memory = torch.cat((history, q), dim=1)
            x = x + block.self_attn(q, memory, memory, need_weights=False)[0]
            q = heads(block.cross.q_proj(block.before_cross(x, time)))
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=block.cross.visible)
            x = x + block.cross.out_proj(y.transpose(1, 2).flatten(2))
            x = x + block.ff(block.before_ff(x, time))
        return self.out(self.final_norm(x, time))


def errors(z, target):
    y = target.detach().float()
    z = z.float()
    dims = (1, 2, 3)
    return torch.stack(
        ((z - y).abs().mean(dims), (z.diff(dim=1) - y.diff(dim=1)).square().mean(dims)),
        dim=1,
    )


class ForecastPolicy(ConditionedVideo):
    def __init__(self, encoder):
        super().__init__(encoder)
        self.predictor = Forecast()
        self.expert = ForecastExpert()

    def prepare(self, frames, prefix, states):
        """Two independent V-JEPA calls batched together. Share text and weights."""
        if frames.shape[1:] != (2, 4, 160, 160, 3) or states.shape != (
            len(frames),
            4,
            8,
        ):
            raise ValueError("Expected two camera histories and four states")
        views = self.observe(frames.flatten(0, 1))
        text = tuple(t.repeat_interleave(2, dim=0) for t in prefix)
        z = self.encode(views, text).unflatten(0, (len(frames), 2))
        return self.predictor.prepare(z, states)

    def losses(self, h, states, actions, targets, noise, tau, clean=0):
        """Per-example losses. Additional clean rows are visual supervision only."""
        if not 0 <= clean <= len(h) or tau.shape != (len(h),):
            raise ValueError("Invalid endpoint count or flow time shape")
        if not torch.all((tau >= 0) & (tau < 1)):
            raise ValueError("The expert must only see flow times in [0,1)")
        x, v = self.apply_noise(actions, noise, tau)
        z = self.predictor(h, x, tau)
        pred = self.expert(x, tau, z, states)
        flow = (pred.float() - v.float()).square().mean((1, 2))
        visual = errors(z, targets)
        if clean:
            end = self.predictor(h[:clean], actions[:clean], tau.new_ones(clean))
            visual = torch.cat([visual, errors(end, targets[:clean])])
        return flow, visual

    def forward(self, frames, prefix, states, actions, targets, noise, tau, clean=0):
        h = self.prepare(frames, prefix, states)
        return self.losses(h, states, actions, targets, noise, tau, clean)

    @torch.no_grad()
    def sample(self, frames, prefix, states, noise, steps=5, reverse=False):
        if steps < 1:
            raise ValueError("Expected a positive integration step count")
        h = self.prepare(frames, prefix, states)
        x = noise
        for j in range(steps):
            tau = x.new_full((len(x),), j / steps)
            z = self.predictor(h, x, tau)
            if reverse:
                z = z.flip(1)
            x = x + self.expert(x, tau, z, states) / steps
        return x
