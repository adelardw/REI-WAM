"""REI-WAM. The public training interface uses standardized actions."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .action import ActionDiT
from .grid import OBS, NEAR, TOTAL, FAR
from .video import VideoBlock, rotary_grid


def pixels(rgb):
    """RGB uint8 [B, T, 160, 160, 3] -> V-JEPA input."""
    x = rgb.permute(0, 4, 1, 2, 3).float() / 255
    mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
    std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)
    return (x - mean) / std


@torch.no_grad()
def future_targets(encoder, future_rgb, lengths):
    """External camera only. lengths counts real future frames before episode end."""
    if future_rgb.ndim != 5 or future_rgb.shape[2:] != (160, 160, 3):
        raise ValueError("Expected external frames [B,T,160,160,3] starting at +1")
    b, t = future_rgb.shape[:2]
    lengths = torch.as_tensor(lengths, device=future_rgb.device)
    if lengths.is_floating_point():
        raise ValueError("Frame counts must be integers")
    if lengths.shape != (b,) or not ((lengths >= 8) & (lengths <= t)).all():
        raise ValueError("Each window needs at least eight real future frames")

    def encode(pairs):
        z = encoder.eval()(pixels(pairs.reshape(-1, 2, 160, 160, 3)))
        return F.layer_norm(z, (768,)).float()

    near = encode(future_rgb[:, :8]).reshape(b, NEAR, 768).half().float()
    ends = lengths.new_tensor(FAR, dtype=torch.long)
    valid = lengths[:, None] >= ends
    far = near.new_zeros(b, len(FAR), 25, 768)
    if valid.any():
        row, col = valid.nonzero(as_tuple=True)
        indices = ends[col, None] - ends.new_tensor([2, 1])
        pairs = future_rgb[row[:, None], indices]
        z = encode(pairs).reshape(-1, 5, 2, 5, 2, 768)
        far[valid] = z.mean((2, 4)).flatten(1, 2)
    return torch.cat((near, far.flatten(1, 2)), 1), valid


def visual_mae(prediction, targets):
    """Same MAE per valid patch, averaged per example."""
    labels, valid = targets
    b = prediction.size(0)
    if labels.shape != prediction.shape or valid.shape != (b, len(FAR)) or valid.dtype != torch.bool:
        raise ValueError("Expected matching future maps and boolean [B,3] validity")
    mask = F.pad(valid.repeat_interleave(25, dim=1), (NEAR, 0), value=True)
    error = (prediction.float() - labels.detach().float()).abs().mean(-1)
    return (error.masked_fill(~mask, 0).sum(1) / mask.sum(1)).mean()


class ReiWAM(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        if len(encoder.blocks) != 12:
            raise ValueError("Expected V-JEPA 2.1 ViT-B/16")
        encoder.requires_grad_(False).eval()
        self.patch_embed = encoder.patch_embed
        self.video_mod_embed = encoder.video_mod_embed
        self.blocks = nn.ModuleList(VideoBlock(block) for block in encoder.blocks)
        self.norm = encoder.norms_block[-1]
        self.action = ActionDiT()
        self.wrist = nn.Parameter(torch.randn(1, 1, 768) * 0.02)
        self.future_query = nn.Parameter(torch.randn(1, 1, 768) * 0.02)

        cos, sin = rotary_grid(encoder.blocks[0].attn)
        self.register_buffer("video_cos", cos, persistent=False)
        self.register_buffer("video_sin", sin, persistent=False)

    @staticmethod
    @torch.no_grad()
    def prefix(qwen, tokenizer, instructions):
        """One Qwen prefill. Keep layers 2, 4, ..., 24 in one-based numbering."""
        tokens = tokenizer([s + "\n" for s in instructions], padding=True, return_tensors="pt")
        tokens = tokens.to(qwen.device)
        valid = tokens.attention_mask.bool()
        positions = (valid.long().cumsum(1) - 1).clamp_min(0)
        cache = qwen.eval()(**tokens, position_ids=positions, use_cache=True).past_key_values
        layers = [torch.stack((layer.keys, layer.values), dim=1) for layer in cache.layers[1::2]]
        return torch.stack(layers, dim=1).half(), valid

    @torch.no_grad()
    def observe(self, rgb):
        if rgb.shape[1:] != (2, 4, 160, 160, 3):
            raise ValueError("Expected [B,2,4,160,160,3], main then wrist")
        x = self.patch_embed(pixels(rgb.flatten(0, 1))) + self.video_mod_embed
        return x.half().float().unflatten(0, (len(rgb), 2))  # Match the training cache.

    def trajectory(self, observed, prefix, states):
        """Return text-conditioned observations and seven flattened future maps."""
        if states.shape != (len(observed), 4, 8):
            raise ValueError("Expected normalized robot history [B,4,8]")
        kv, mask = prefix
        batch = len(observed)
        if observed.shape != (batch, 2, 200, 768):
            raise ValueError("Expected patch embeddings [B,2,200,768]")
        if mask.ndim != 2 or mask.dtype != torch.bool or mask.size(0) != batch:
            raise ValueError("Expected a boolean text mask [B, L]")
        if kv.shape != (batch, 12, 2, 2, mask.size(1), 64):
            raise ValueError("Expected Qwen KV [B, 12, 2, 2, L, 64]")

        main, wrist = observed.unbind(1)
        queries = self.future_query.expand(batch, TOTAL - OBS, -1)
        x = torch.cat((main, wrist + self.wrist, queries), dim=1)
        rotation = self.video_cos, self.video_sin
        for i, block in enumerate(self.blocks):
            if self.training and torch.is_grad_enabled():
                x = checkpoint(block, x, kv[:, i], mask, rotation, use_reentrant=False)
            else:
                x = block(x, kv[:, i], mask, rotation)
        z = self.norm(x)
        return z[:, :OBS], z[:, OBS:]

    def prepare(self, observed, prefix, states):
        obs, future = self.trajectory(observed, prefix, states)
        return future, self.action.context(obs, future, prefix, states)

    @staticmethod
    def apply_noise(actions, noise, tau):
        noisy = noise.lerp(actions, tau.reshape(-1, 1, 1))
        return noisy, actions - noise

    def predict_velocity(self, noisy, tau, context):
        return self.action(noisy, tau, context)

    def forward(self, observed, prefix, states, targets, actions, *, noise=None, tau=None):
        """Train both paths together. Only the loss sees the actual future."""
        if noise is None:
            noise = torch.randn_like(actions)
        if tau is None:
            tau = torch.rand(len(actions), device=actions.device)
        z, context = self.prepare(observed, prefix, states)
        if actions.shape != (len(z), 8, 7):
            raise ValueError("Expected actions [B,8,7]")
        noisy, velocity = self.apply_noise(actions, noise, tau)
        pred = self.predict_velocity(noisy, tau, context)
        flow = F.mse_loss(pred, velocity)
        video = visual_mae(z, targets)
        return {"loss": flow + video, "flow_mse": flow, "video_mae": video}

    @torch.no_grad()
    def sample(self, observed, prefix, states, *, steps=5, noise=None):
        """Return eight standardized actions, reusing one forecast throughout."""
        if steps < 1:
            raise ValueError("Euler steps must be positive")
        z, context = self.prepare(observed, prefix, states)
        x = torch.randn(len(z), 8, 7, device=z.device) if noise is None else noise
        for i in range(steps):
            tau = x.new_full((len(z),), i / steps)
            x = x + self.predict_velocity(x, tau, context) / steps
        return x

    def learned_state(self):
        return {k: p.detach().cpu() for k, p in self.named_parameters() if p.requires_grad}

    def restore(self, weights):
        expected = {k for k, p in self.named_parameters() if p.requires_grad}
        if expected != weights.keys():
            raise ValueError("Expected the complete set of REI-WAM trainable parameters")
        self.load_state_dict(weights, strict=False)
