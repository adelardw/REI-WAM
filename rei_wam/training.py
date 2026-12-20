"""One REI-WAM update on a prepared batch of 24 cached windows."""

import math

import torch


def optimizer_for(model):
    lora = [p for p in model.blocks.parameters() if p.requires_grad]
    expert = [
        p
        for name, p in model.named_parameters()
        if p.requires_grad and not name.startswith("blocks.")
    ]
    return torch.optim.AdamW(
        [{"params": lora, "lr": 1e-4}, {"params": expert, "lr": 2.2e-4}],
        weight_decay=0.01,
    )


def train_step(model, optimizer, step, observed, prefix, states, targets, actions):
    """Order: 12 Spatial, 6 Goal, then 3 adjacent pairs with different goals."""
    if len(actions) != 24 or not 1 <= step <= 50_000:
        raise ValueError("Expected 24 samples and a one-based step in [1, 50000]")
    model.train()
    progress = max(0, step - 300) / (50_000 - 300)
    factor = min(1, step / 300) * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))
    for group, peak in zip(optimizer.param_groups, (1e-4, 2.2e-4)):
        group["lr"] = peak * factor

    # Paired instructions share the same starting noise and flow time.
    noise = torch.randn_like(actions)
    tau = torch.rand(24, device=actions.device)
    noise[19::2] = noise[18::2].clone()
    tau[19::2] = tau[18::2].clone()

    kv, valid = prefix
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for start in range(0, 24, 4):
        rows = slice(start, start + 4)
        losses = model(
            observed[rows],
            (kv[rows], valid[rows]),
            states[rows],
            tuple(t[rows] for t in targets),
            actions[rows],
            noise=noise[rows],
            tau=tau[rows],
        )
        loss = losses["loss"] / 6
        loss.backward()
        total += loss.detach()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return total.item()
