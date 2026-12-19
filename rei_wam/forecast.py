"""Single context-only prediction, shared by every action flow evaluation."""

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

    def forward(self, views, state):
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

        near = self.norm(decode(self.positions[200:])).reshape(len(state), 4, 100, 384)
        if not self.multiscale:
            return near
        far = self.norm(decode(self.far_positions)).reshape(len(state), 3, 25, 384)
        return near, far

    def visual(self, z):
        """Training target space only. The expert reads the 384-d hidden maps."""
        return tuple(self.out(v) for v in z) if isinstance(z, tuple) else self.out(z)


def heads(x):
    return x.unflatten(-1, (12, 64)).transpose(1, 2)


class ExpertDropout(nn.Module):
    """Inverted dropout with a private stream reset once per optimizer step."""

    def __init__(self):
        super().__init__()
        self.p = 0.0
        self.rng = None

    def begin_step(self, p, seed, device):
        if not 0 <= p < 1:
            raise ValueError("Invalid FFN dropout probability")
        self.p = p
        if p:
            if self.rng is None or self.rng.device != device:
                self.rng = torch.Generator(device=device)
            self.rng.manual_seed(seed)

    def forward(self, x):
        if not self.training or not self.p:
            return x
        keep = torch.rand(x.shape, device=x.device, generator=self.rng) >= self.p
        return x * keep / (1 - self.p)


class ForecastExpert(ActionDiT):
    """Only forecast maps, noisy actions, time and state reach the expert."""

    def __init__(self, multiscale=False, *, width=256):
        super().__init__(width=width)
        if multiscale:
            self.far_gate = nn.Parameter(torch.zeros(()))
        self.kv = nn.Linear(384, 1536, bias=False)
        self.time[1] = nn.Sequential(self.time[1], nn.Dropout(0.05))
        self.ffn_dropout = ExpertDropout()
        self.residual_dropout = nn.Dropout(0.0)
        # True permits a patch in scaled_dot_product_attention.
        local = torch.arange(8)[:, None] // 2 == torch.arange(400)[None, :] // 100
        for i, block in enumerate(self.blocks):
            block.cross.visible = local if i == 0 else torch.ones_like(local)
            # Preserve ff.0 and ff.2 checkpoint keys. Each call draws a new mask.
            block.ff[1] = nn.Sequential(block.ff[1], self.ffn_dropout)

    def set_dropout(self, *, attention, residual):
        if not (0 <= attention < 1 and 0 <= residual < 1):
            raise ValueError("Dropout probabilities must be in [0, 1)")
        for block in self.blocks:
            block.self_attn.dropout = attention
        self.residual_dropout.p = residual

    def context(self, z, states):
        near, far = z if isinstance(z, tuple) else (z, None)
        maps = near.flatten(1, 2)
        if far is not None:
            maps = torch.cat((maps, far.flatten(1, 2)), dim=1)
        k, v = map(heads, self.kv(maps).chunk(2, dim=-1))
        history = self.state_norm(self.state_proj(states) + self.state_pos)
        return k, v, history

    def forward(self, x, tau, context):
        keys, values, history = context
        k, v = keys[:, :, :400], values[:, :, :400]
        angles = tau.view(-1, 1) * self.freq
        time = self.time(torch.cat([angles.cos(), angles.sin()], dim=-1))
        x = self.noisy(x) + self.chunk
        for i, block in enumerate(self.blocks):
            q = block.before_self(x, time)
            memory = torch.cat((history, q), dim=1)
            update = block.self_attn(q, memory, memory, need_weights=False)[0]
            x = x + self.residual_dropout(update)

            # Functional SDPA needs an explicit zero in eval mode, unlike MHA.
            p = block.self_attn.dropout if self.training else 0.0
            q = heads(block.cross.q_proj(block.before_cross(x, time)))
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=block.cross.visible, dropout_p=p
            )
            if i == 1 and keys.size(2) > 400:
                fk, fv = keys[:, :, 400:], values[:, :, 400:]
                far_update = F.scaled_dot_product_attention(q, fk, fv, dropout_p=p)
                y = y + self.far_gate.tanh() * far_update
            update = block.cross.out_proj(y.transpose(1, 2).flatten(2))
            x = x + self.residual_dropout(update)
            x = x + self.residual_dropout(block.ff(block.before_ff(x, time)))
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
    def __init__(self, encoder, multiscale=False, *, expert_width=256):
        super().__init__(encoder)
        self.predictor = Forecast(multiscale)
        self.expert = ForecastExpert(multiscale, width=expert_width)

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
        return self.predictor(z, states)

    def losses(self, z, states, actions, targets, noise, tau):
        if tau.shape != (len(states),) or not torch.all((tau >= 0) & (tau < 1)):
            raise ValueError("Invalid flow time")
        x, v = self.apply_noise(actions, noise, tau)
        pred = self.expert(x, tau, self.expert.context(z, states))
        flow = (pred.float() - v.float()).square().mean((1, 2))
        return flow, errors(self.predictor.visual(z), targets)

    def forward(self, frames, prefix, states, actions, targets, noise, tau):
        z = self.prepare(frames, prefix, states)
        return self.losses(z, states, actions, targets, noise, tau)

    @torch.no_grad()
    def sample(self, frames, prefix, states, noise, steps=5, reverse=False):
        if steps < 1:
            raise ValueError("Expected a positive integration step count")
        z = self.prepare(frames, prefix, states)
        if reverse:
            z = tuple(t.flip(1) for t in z) if isinstance(z, tuple) else z.flip(1)
        context = self.expert.context(z, states)
        x = noise
        for j in range(steps):
            tau = x.new_full((len(x),), j / steps)
            x = x + self.expert(x, tau, context) / steps
        return x
