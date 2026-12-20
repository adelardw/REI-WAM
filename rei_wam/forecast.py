"""An action-conditioned forecast, updated at every flow evaluation."""

import torch
from torch import nn
from torch.nn import functional as F

from .action import ActionDiT
from .model import ConditionedVideo
from .predictor import Predictor, position

FAR = (16, 32, 64)


def far_positions():
    # Time 1 is the last observed tubelet. Each coarse cell covers 2x2 patches.
    axes = torch.meshgrid(
        1 + torch.tensor(FAR) / 2,
        torch.arange(5) * 2 + 0.5,
        torch.arange(5) * 2 + 0.5,
        indexing="ij",
    )
    return torch.cat([position(axis.flatten(), 128) for axis in axes], dim=-1)


class Forecast(Predictor):
    def __init__(self, multiscale=False):
        super().__init__()
        self.multiscale = multiscale
        if multiscale:
            self.register_buffer("far_positions", far_positions(), persistent=False)
        self.wrist = nn.Parameter(torch.randn(1, 1, 384) * 0.02)
        self.command = nn.Linear(7, 384)
        self.time = nn.Linear(1, 384, bias=False)
        self.register_buffer("slots", position(torch.arange(8), 384), persistent=False)
        self.q_norm = nn.LayerNorm(384)
        self.kv_norm = nn.LayerNorm(384)
        self.read = nn.MultiheadAttention(384, 8, batch_first=True)
        # True blocks a command in MultiheadAttention. Map h reads commands 1..2h.
        blocked = torch.arange(8)[None, :] // 2 > torch.arange(400)[:, None] // 100
        if multiscale:
            blocked = F.pad(blocked, (0, 0, 0, 75), value=False)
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

        def decode(pos):
            h = (self.query + pos).expand(len(state), -1, -1)
            for block in self.blocks:
                h = block(h, memory)
            return h

        near = decode(self.positions[200:])
        if self.multiscale:
            return torch.cat([near, decode(self.far_positions)], dim=1)
        return near

    def forward(self, h, x, tau):
        t = tau.reshape(-1, 1, 1)
        kv = self.kv_norm(self.command(torch.zeros_like(x)) + self.slots + self.time(t))
        delta = self.read(
            self.q_norm(h), kv, kv, attn_mask=self.blocked, need_weights=False
        )[0]
        z = self.out(self.norm(h + t * delta))
        near = z[:, :400].reshape(len(h), 4, 100, 768)
        if self.multiscale:
            return near, z[:, 400:].reshape(len(h), 3, 25, 768)
        return near


def heads(x):
    return x.unflatten(-1, (12, 64)).transpose(1, 2)


class ForecastExpert(ActionDiT):
    """Only forecast maps, noisy actions, time and state reach the expert."""

    def __init__(self, multiscale=False):
        super().__init__()
        if multiscale:
            self.far_gate = nn.Parameter(torch.zeros(()))
        self.kv = nn.Linear(768, 1536, bias=False)
        # True permits a patch in scaled_dot_product_attention.
        local = torch.arange(8)[:, None] // 2 == torch.arange(400)[None, :] // 100
        for i, block in enumerate(self.blocks):
            block.cross.visible = local if i == 0 else torch.ones_like(local)

    def forward(self, x, tau, z, states):
        far = None
        if isinstance(z, tuple):
            z, far = z
        z = F.layer_norm(z.flatten(1, 2), (768,))
        k, v = map(heads, self.kv(z).chunk(2, dim=-1))
        history = self.state_norm(self.state_proj(states) + self.state_pos)
        angles = tau.view(-1, 1) * self.freq
        time = self.time(torch.cat([angles.cos(), angles.sin()], dim=-1))
        x = self.noisy(x) + self.chunk
        for i, block in enumerate(self.blocks):
            q = block.before_self(x, time)
            memory = torch.cat((history, q), dim=1)
            x = x + block.self_attn(q, memory, memory, need_weights=False)[0]
            q = heads(block.cross.q_proj(block.before_cross(x, time)))
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=block.cross.visible)
            if i == 1 and far is not None:
                pooled = F.layer_norm(far.flatten(1, 2), (768,))
                fk, fv = map(heads, self.kv(pooled).chunk(2, dim=-1))
                y = y + self.far_gate.tanh() * F.scaled_dot_product_attention(q, fk, fv)
            x = x + block.cross.out_proj(y.transpose(1, 2).flatten(2))
            x = x + block.ff(block.before_ff(x, time))
        return self.out(self.final_norm(x, time))


def errors(z, target):
    if isinstance(z, tuple):
        near, far = z
        if not isinstance(target, tuple):  # Original held-out clips span eight frames.
            return errors(near, target)
        y, distant, valid = target
        mae, motion = errors(near, y).unbind(1)
        gap = (far.float() - distant.detach().float()).abs().mean((2, 3))
        distant_mae = gap.masked_fill(~valid, 0).sum(1) / valid.sum(1).clamp_min(1)
        return torch.stack((mae + 0.2 * distant_mae, motion), dim=1)
    y = target.detach().float()
    z = z.float()
    dims = (1, 2, 3)
    return torch.stack(
        ((z - y).abs().mean(dims), (z.diff(dim=1) - y.diff(dim=1)).square().mean(dims)),
        dim=1,
    )


class ForecastPolicy(ConditionedVideo):
    def __init__(self, encoder, multiscale=False):
        super().__init__(encoder)
        self.predictor = Forecast(multiscale)
        self.expert = ForecastExpert(multiscale)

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
            subset = (
                tuple(t[:clean] for t in targets)
                if isinstance(targets, tuple)
                else targets[:clean]
            )
            visual = torch.cat([visual, errors(end, subset)])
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
                z = tuple(t.flip(1) for t in z) if isinstance(z, tuple) else z.flip(1)
            x = x + self.expert(x, tau, z, states) / steps
        return x
