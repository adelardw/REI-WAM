"""REI-WAM. The public training interface uses standardized actions."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .action import ActionDiT
from .predictor import Predictor
from .video import VideoBlock, rotary_grid


def pixels(rgb):
    """RGB uint8 [B, T, 160, 160, 3] -> V-JEPA input."""
    x = rgb.permute(0, 4, 1, 2, 3).float() / 255
    mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
    std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)
    return (x - mean) / std


@torch.no_grad()
def future_targets(encoder, future_rgb):
    """Encode four independent frame pairs with the original frozen V-JEPA."""
    if future_rgb.shape[1:] != (8, 160, 160, 3):
        raise ValueError("Expected eight future RGB frames per sample")
    pairs = future_rgb.reshape(-1, 2, 160, 160, 3)
    z = encoder.eval()(pixels(pairs))
    z = F.layer_norm(z, (768,)).reshape(len(future_rgb), 4, 100, 768)
    return z.half().float()  # Match the training cache.


class ConditionedVideo(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        if len(encoder.blocks) != 12:
            raise ValueError("Expected V-JEPA 2.1 ViT-B/16")
        encoder.requires_grad_(False).eval()
        self.patch_embed = encoder.patch_embed
        self.video_mod_embed = encoder.video_mod_embed
        self.blocks = nn.ModuleList(VideoBlock(block) for block in encoder.blocks)
        self.norm = encoder.norms_block[-1]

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
        if rgb.shape[1:] != (4, 160, 160, 3):
            raise ValueError("Expected four observed RGB frames per sample")
        x = self.patch_embed(pixels(rgb)) + self.video_mod_embed
        return x.half().float()  # Match the training cache.

    def encode(self, observed, prefix):
        kv, mask = prefix
        batch = len(observed)
        if observed.shape != (batch, 200, 768):
            raise ValueError("Expected two observed tubelets [B, 200, 768]")
        if mask.ndim != 2 or mask.dtype != torch.bool or mask.size(0) != batch:
            raise ValueError("Expected a boolean text mask [B, L]")
        if kv.shape != (batch, 12, 2, 2, mask.size(1), 64):
            raise ValueError("Expected Qwen KV [B, 12, 2, 2, L, 64]")

        x = observed
        rotation = self.video_cos, self.video_sin
        for i, block in enumerate(self.blocks):
            if self.training and torch.is_grad_enabled():
                x = checkpoint(block, x, kv[:, i], mask, rotation, use_reentrant=False)
            else:
                x = block(x, kv[:, i], mask, rotation)
        return self.norm(x)

    @staticmethod
    def apply_noise(actions, noise, tau):
        noisy = noise.lerp(actions, tau.reshape(-1, 1, 1))
        return noisy, actions - noise

    def learned_state(self):
        return {k: p.detach().cpu() for k, p in self.named_parameters() if p.requires_grad}

    def restore(self, weights):
        expected = {k for k, p in self.named_parameters() if p.requires_grad}
        if expected != weights.keys():
            raise ValueError("Expected the complete set of REI-WAM trainable parameters")
        self.load_state_dict(weights, strict=False)


class ReiWAM(ConditionedVideo):
    """Original policy for historical checkpoints and benchmark scripts."""

    def __init__(self, encoder):
        super().__init__(encoder)
        self.action = ActionDiT()
        self.predictor = Predictor()

    def trajectory(self, observed, prefix, states):
        """Return text-conditioned observations and the predicted four-map future."""
        if states.shape != (len(observed), 4, 8):
            raise ValueError("Expected normalized robot history [B,4,8]")
        obs = self.encode(observed, prefix)
        return obs, self.predictor(obs, states)

    def prepare(self, observed, prefix, states):
        obs, future = self.trajectory(observed, prefix, states)
        return future, self.action.context(obs, future, prefix, states)

    def predict_velocity(self, noisy, tau, context):
        return self.action(noisy, tau, context)

    def forward(self, observed, prefix, states, targets, actions, *, noise=None, tau=None):
        """Train both paths together. Only the loss sees the actual future."""
        if noise is None:
            noise = torch.randn_like(actions)
        if tau is None:
            tau = torch.rand(len(actions), device=actions.device)
        z, context = self.prepare(observed, prefix, states)
        if targets.shape != z.shape or actions.shape != (len(z), 8, 7):
            raise ValueError("Expected targets [B,4,100,768] and actions [B,8,7]")
        noisy, velocity = self.apply_noise(actions, noise, tau)
        pred = self.predict_velocity(noisy, tau, context)
        flow = F.mse_loss(pred, velocity)
        video = F.l1_loss(z, targets.detach())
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
