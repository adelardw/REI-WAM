"""One REI-WAM update on a prepared batch of 24 windows."""

import math

import torch


@torch.no_grad()
def augment_rgb(rgb, step, seed=1912):
    """Match photometric transforms across cameras, time and instruction pairs."""
    if rgb.dtype != torch.uint8 or rgb.ndim != 6 or rgb.shape[:3] != (24, 2, 4) or rgb.shape[-1] != 3:
        raise ValueError("Expected uint8 RGB [24,2,4,H,W,3]")
    rng = torch.Generator().manual_seed(seed * 1_000_003 + step)
    draw = torch.rand(24, 4, generator=rng)
    draw[19::2] = draw[18::2].clone()
    apply, light, contrast, saturation = draw.to(rgb.device).view(24, 4, 1, 1, 1, 1, 1).unbind(1)
    x = rgb.float()
    gray = (x * x.new_tensor([0.299, 0.587, 0.114])).sum(-1, keepdim=True)
    x = gray + (x - gray) * (0.8 + 0.4 * saturation)
    x = (x - 127.5) * (0.8 + 0.4 * contrast) + 127.5
    x = (x * (0.8 + 0.4 * light)).round().clamp_(0, 255).byte()
    return torch.where(apply < 0.7, x, rgb)


STEPS = 100_000
WARMUP = 20_000
INITIAL = 6e-6
PEAK = 1.41e-4
FLOOR = 6e-5
FIRST_VALIDATION = 50_000


def validate_at(step):
    return FIRST_VALIDATION <= step <= STEPS and step % 10_000 == 0


def learning_rate(step):
    if not 1 <= step <= STEPS:
        raise ValueError("Update outside the 100k schedule")
    if step <= WARMUP:
        return INITIAL + (PEAK - INITIAL) * (step - 1) / (WARMUP - 1)
    phase = (step - WARMUP) / (STEPS - WARMUP)
    return FLOOR + (PEAK - FLOOR) * (1 + math.cos(math.pi * phase)) / 2


def optimizer_for(model):
    lora = [p for p in model.blocks.parameters() if p.requires_grad]
    expert = [
        p
        for name, p in model.named_parameters()
        if p.requires_grad and not name.startswith("blocks.")
    ]
    return torch.optim.AdamW(
        [{"params": lora, "lr": learning_rate(1)}, {"params": expert, "lr": learning_rate(1)}],
        weight_decay=0.01,
    )


def prepare_inputs(model, observed, prefix, step, seed, augment):
    """Use a text-only cache or a callable that rebuilds image-conditioned K/V."""
    if observed.ndim == 6:
        rgb = augment_rgb(observed, step, seed) if augment else observed
        if callable(prefix):
            prefix = prefix(rgb[:, 0, -1])
        observed = model.observe(rgb)
    elif augment:
        raise ValueError("RGB augmentation needs raw frames. Set augment=False for patch caches.")
    elif callable(prefix):
        raise ValueError("Image-conditioned prefill requires RGB windows")
    return observed, prefix


def train_step(model, optimizer, step, observed, prefix, states, targets, actions,
               *, seed=1912, augment=True, metrics=None):
    """Order: 18 ordinary windows, then 3 adjacent pairs with different goals."""
    if len(actions) != 24:
        raise ValueError("Expected 24 samples")
    observed, prefix = prepare_inputs(model, observed, prefix, step, seed, augment)
    model.train()
    if hasattr(model, "blocks"):
        model.blocks.eval()  # Keep frozen dropout off. LoRA gradients remain enabled.
    for group in optimizer.param_groups:
        group["lr"] = learning_rate(step)
    # Paired instructions share the same starting noise and flow time.
    noise = torch.randn_like(actions)
    tau = torch.rand(24, device=actions.device)
    noise[19::2] = noise[18::2].clone()
    tau[19::2] = tau[18::2].clone()

    kv, valid = prefix
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    parts = {"flow_mse": 0.0, "video_mae": 0.0}
    # Keep both members of each instruction pair free of independent dropout.
    # eval() only changes module behavior. Gradients still update the expert.
    try:
        for start, end in ((0, 4), (4, 8), (8, 12), (12, 16), (16, 18), (18, 22), (22, 24)):
            model.action.train(start < 18)
            rows = slice(start, end)
            losses = model(
                observed[rows],
                (kv[rows], valid[rows]),
                states[rows],
                tuple(t[rows] for t in targets),
                actions[rows],
                noise=noise[rows],
                tau=tau[rows],
            )
            loss = losses["loss"] * ((end - start) / 24)
            loss.backward()
            total += loss.detach()
            if metrics is not None:
                for key in parts:
                    parts[key] += losses[key].detach() * ((end - start) / 24)
    finally:
        model.action.train()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    if metrics is not None:
        metrics.update({k: v.item() for k, v in parts.items()}, grad_norm=norm.item())
    return total.item()
