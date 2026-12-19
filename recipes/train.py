"""Train a new policy. Only a compatible checkpoint in this run may resume it."""

import argparse
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from rei_wam import ForecastPolicy
from rei_wam.backbones import load_video
from rei_wam.training import optimizer_for

from .batches import Windows, far_targets
from .data import REVISION, SUITES, digest
from .integrity import write_json
from .protocol import BUDGETS, LAJEPA, REFERENCE_WEIGHT, visual_weight
from .protocol import EXPERT_DROPOUT, FFN_PROBABILITY
from .protocol import (
    ATTENTION_PROBABILITY,
    COMPACT_BUDGETS,
    COMPACT_LOW_LR,
    COMPACT_WIDTH,
    REGULARIZED,
    FULL_WARMUP,
    RESIDUAL_PROBABILITY,
)

FFN_SEED_OFFSET = 10_000_000


def configure_dropout(model, budget_name, step):
    if budget_name not in (EXPERT_DROPOUT, *REGULARIZED):
        return
    active = step > BUDGETS[budget_name].warmup
    model.expert.ffn_dropout.begin_step(
        FFN_PROBABILITY if active else 0.0,
        seed=FFN_SEED_OFFSET + step,
        device=model.expert.kv.weight.device,
    )
    if budget_name in REGULARIZED:
        model.expert.set_dropout(
            attention=ATTENTION_PROBABILITY if active else 0.0,
            residual=RESIDUAL_PROBABILITY if active else 0.0,
        )


@torch.no_grad()
def module_grad_norms(model):
    """Measure the accumulated gradients before global clipping."""
    groups = {f"lora_{i}": block.attn.qkv for i, block in enumerate(model.blocks, 1)}
    groups.update(predictor=model.predictor, expert=model.expert)
    norms = []
    for module in groups.values():
        values = [p.grad.norm() for p in module.parameters() if p.grad is not None]
        if not values:
            raise RuntimeError("Missing gradients in a trainable module")
        norms.append(torch.stack(values).norm())
    return dict(zip(groups, torch.stack(norms).tolist()))


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def mixed(device):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda")


def sample_rows(n, batch, step, probe=0, shuffle=False):
    rng = np.random.default_rng([1912, step, probe])
    if not shuffle or probe:
        return rng.integers(0, n, batch)
    epoch, offset = divmod(step - 1, n // batch)
    order = np.random.default_rng([1912, epoch]).permutation(n)
    return order[offset * batch : (offset + 1) * batch]


def draw_time(budget, gen):
    u = torch.rand(budget.batch, generator=gen, device="cpu")
    if budget.time == "uniform":
        return u
    # Inverse CDF of Beta(1.5, 1). Our time increases from noise to actions.
    b = u.pow(2 / 3)
    if budget.time == "beta":
        return 0.999 * (1 - b)
    if budget.time == "vjepa":
        return ((0.999 - b.clamp(max=0.999)) / 0.999).clamp(
            max=1 - torch.finfo(u.dtype).eps
        )
    raise ValueError(budget.time)


def compute(model, encoder, data, budget, step, micro, weight, probe=0, shuffle=False):
    """Global denominators apply once across all microbatches."""
    rows = sample_rows(len(data.rows), budget.batch, step, probe, shuffle)
    gen = torch.Generator().manual_seed(1912 + step + probe * 1000000)
    noise = torch.randn(budget.batch, 8, 7, generator=gen, device="cpu").to(data.device)
    tau = draw_time(budget, gen).to(data.device)
    pictures = None
    observations = [] if getattr(data, "augment_observations", False) else None
    if budget.multiscale:
        # Eight calibration probes must sample two paired updates, like training.
        stride = 1000001 if budget == BUDGETS[FULL_WARMUP] else 1000000
        pictures = data.plan(rows, noise, tau, step + probe * stride, observations)
    totals = torch.zeros(3, device=data.device)
    if probe:
        params = [p for p in model.parameters() if p.requires_grad]
        buffers = [[torch.zeros_like(p) for p in params] for _ in range(2)]
    for start in range(0, budget.batch, micro):
        sub = slice(start, start + micro)
        with mixed(data.device):
            batch = data.get(
                rows[sub],
                encoder,
                pictures=pictures,
                offset=start,
                observations=observations,
            )
            fm, vis = model(**batch, noise=noise[sub], tau=tau[sub])
        a = fm.sum() / budget.batch
        z = vis.sum(dim=0) / (budget.batch)
        totals += torch.cat((a.detach()[None], z.detach()))
        if probe:
            for i, loss in enumerate([a, z.sum()]):
                grads = torch.autograd.grad(
                    loss, params, retain_graph=i == 0, allow_unused=True
                )
                for b, g in zip(buffers[i], grads):
                    if g is not None:
                        b.add_(g)
        else:
            (a + weight * z.sum()).backward()
    if probe:
        return {p: (f, v) for p, f, v in zip(params, *buffers)}
    return totals


def calibrate(model, encoder, data, opt, budget, micro):
    """One calibration. Use fixed, bias-corrected AdamW second moments."""
    scales = {}
    for group in opt.param_groups:
        for p in group["params"]:
            state = opt.state[p]
            bias = 1 - group["betas"][1] ** int(state["step"])
            scales[p] = (
                (state["exp_avg_sq"] / bias).sqrt().add_(group["eps"]).reciprocal_()
            )
    ratios = []
    for probe in range(1, 9):
        grads = compute(model, encoder, data, budget, budget.warmup, micro, 1.0, probe)
        row = []
        for module in [model.blocks, model.predictor]:
            params = [p for p in module.parameters() if p.requires_grad]
            norms = [
                torch.stack([(scales[p] * grads[p][i]).norm() for p in params]).norm()
                for i in [0, 1]
            ]
            row.append(float(norms[0] / norms[1]))
        ratios.append(row)
    if not np.isfinite(ratios).all() or np.min(ratios) <= 0:
        raise ValueError(f"Invalid calibration {ratios}")
    weight = float(np.sqrt(np.prod(np.median(ratios, axis=0))))
    print(
        json.dumps({"event": "calibration", "weight": weight, "ratios": ratios}),
        flush=True,
    )
    return weight


@torch.no_grad()
def validate(model, encoder, data, micro, weight, far_labels=None, *, budget):
    """One draw per window from the training law, paired across checkpoints."""
    if budget.multiscale and far_labels is None:
        raise ValueError("Multiscale validation requires far targets")
    was_training = model.training
    model.eval()
    n = len(data.ids)
    gen = torch.Generator().manual_seed(2027)
    noise = torch.randn(n, 8, 7, generator=gen, device="cpu").to(data.device)
    tau = draw_time(replace(budget, batch=n), gen).to(data.device)
    sums = torch.zeros(3, dtype=torch.float64)
    distant = torch.zeros(3, dtype=torch.float64)
    for start in range(0, n, micro):
        ids = np.arange(start, min(start + micro, n))
        with mixed(data.device):
            batch = data.get(ids, encoder, validation=True)
            states = batch["states"]
            h = model.prepare(batch["frames"], batch["prefix"], states)
            if far_labels is not None:
                rgb, indices, valid = far_labels
                frames = torch.as_tensor(
                    rgb[indices[ids][valid[ids]]], device=data.device
                )
                mask = torch.as_tensor(valid[ids], device=data.device)
                y = far_targets(encoder, frames, mask)
                batch["targets"] = (batch["targets"], y, mask)
                _, far = model.predictor.visual(h)
                gap = (far.float() - y).abs().mean((2, 3))
                distant += gap.masked_fill(~mask, 0).sum(0).cpu()
            flow, visual = model.losses(
                h, states, batch["actions"], batch["targets"], noise[ids], tau[ids]
            )
            sums[0] += flow.sum().cpu()
            sums[1:] += visual.sum(0).cpu()
    means = sums / n
    fm, mae, motion = means.tolist()
    model.train(was_training)
    if not torch.isfinite(means).all():
        raise ValueError("Nonfinite validation")
    extra = {}
    if far_labels is not None:
        counts = torch.as_tensor(far_labels[2].sum(0))
        if not (counts > 0).all() or not distant.isfinite().all():
            raise ValueError("Invalid far validation coverage")
        extra = {
            "far_mae_by_horizon": (distant / counts).tolist(),
            "far_counts": counts.tolist(),
            "far_gate": float(model.expert.far_gate.tanh()),
        }
    return {
        **extra,
        "episodes": n,
        "flow": fm,
        "flow_sampling": {"time": budget.time, "seed": 2027, "draws_per_window": 1},
        "video_mae": mae,
        "motion_mse": motion,
        "loss": fm + weight * (mae + motion),
        "weight": weight,
    }


def load(args):
    if args.device == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("The GPU recipes require native BF16 support")
    torch.manual_seed(1912)
    torch.set_num_threads(3)
    sys.path.insert(0, str(args.assets.resolve() / "vjepa2"))
    enc = load_video(args.assets / "vision/model.safetensors").to(args.device)
    name = getattr(args, "budget", "rei")
    model = ForecastPolicy(
        enc,
        multiscale=BUDGETS[name].multiscale,
        expert_width=COMPACT_WIDTH if name in COMPACT_BUDGETS else 256,
    ).to(args.device)
    return enc, model


def train(args):
    budget = BUDGETS[args.budget]
    suites = (args.suite,) if args.suite else SUITES
    if bool(args.suite) != (args.budget == "oft"):
        raise ValueError("Only the OFT budget takes a single --suite")
    if budget.batch % args.micro or not 1 <= args.until <= budget.steps:
        raise ValueError("Invalid training length or microbatch")
    enc, model = load(args)
    opt = optimizer_for(model)
    for group in opt.param_groups:
        group["betas"] = (0.9, budget.beta2)
        group["weight_decay"] = budget.decay
    reader = None
    if budget.multiscale:
        from rei_wam.internvl import WEIGHTS, InstructionReader

        path = args.assets / "internvl3-1b"
        if digest(path / "model.safetensors") != WEIGHTS:
            raise ValueError("Unexpected InternVL weights")
        reader = InstructionReader(path, args.device)
    data = Windows(args.root, args.prepared, suites, args.device, reader)
    data.augment_observations = args.budget == LAJEPA
    if data.augment_observations:
        import cv2

        cv2.setNumThreads(1)
    config = dict(
        architecture="static-z384-multiscale" if budget.multiscale else "static-z384-dual",
        recipe=digest(args.run / "recipe.json")
        if (args.run / "recipe.json").exists()
        else None,
        smoke=args.smoke,
        z_width=384, time_mlp_dropout=0.05,
        seed=1912,
        revision=REVISION,
        suites=list(suites),
        steps=budget.steps,
        windows=len(data.rows),
        micro=args.micro,
        budget=args.budget,
        schedule=asdict(budget),
        **data.stats,
    )
    if budget.multiscale:
        config.update(
            initialization="scratch",
            vlm=WEIGHTS,
            image_rows=budget.batch // 8,
            pair_count=len(data.pairs),
        )
    if args.budget == EXPERT_DROPOUT:
        config["expert_ffn_dropout"] = dict(
            p=FFN_PROBABILITY, first_step=budget.warmup + 1, seed_offset=FFN_SEED_OFFSET
        )
    if args.budget in REGULARIZED:
        config["expert_width"] = model.expert.chunk.shape[-1]
        config["expert_dropout"] = dict(
            ffn=FFN_PROBABILITY,
            ffn_seed_offset=FFN_SEED_OFFSET,
            attention=ATTENTION_PROBABILITY,
            residual=RESIDUAL_PROBABILITY,
            first_step=budget.warmup + 1,
        )
    if data.augment_observations:
        config["augmentation"] = {
            "recipe": "La-JEPA table 11, observations only",
            "sha256": digest(Path(__file__).with_name("augmentation.py")),
            "opencv": cv2.__version__,
            "visual_weight_after_warmup": REFERENCE_WEIGHT,
        }
    args.run.mkdir(parents=True, exist_ok=True)
    config_path = args.run / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Run directory belongs to another configuration")
    if not config_path.exists():
        write_json(config_path, config)
    path = args.run / "latest.pt"
    start, weight = 0, 1.0
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError("Incompatible checkpoint")
        model.restore(state["model"])
        opt.load_state_dict(state["optimizer"])
        start, weight = state["step"], state["weight"]
        del state
    if start > args.until:
        raise ValueError("Cannot rewind latest checkpoint")
    if budget.multiscale:
        if start == 0:
            up = [block.attn.qkv.up.weight for block in model.blocks]
            if opt.state or any(torch.count_nonzero(w).item() for w in up):
                raise ValueError("Expected fresh AdamW and zero initial LoRA updates")
        print(
            json.dumps(
                {
                    "event": "resume" if start else "scratch",
                    "step": start,
                    "adam_states": len(opt.state),
                    "trainable": sum(
                        p.numel() for p in model.parameters() if p.requires_grad
                    ),
                    "weight": weight,
                }
            ),
            flush=True,
        )
    model.train()
    enc.eval()
    t0 = time.monotonic()
    weights = args.run / f"model-{args.until}.pt"
    clipped = torch.zeros((), device=args.device)
    last_log = start
    for step in range(start + 1, args.until + 1):
        torch.manual_seed(step + 1912)
        configure_dropout(model, args.budget, step)
        for group, lr in zip(opt.param_groups, budget.rates(step)):
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        totals = compute(
            model,
            enc,
            data,
            budget,
            step,
            args.micro,
            weight,
            shuffle=args.budget == "fastwam",
        )
        log_step = step == start + 1 or step % 50 == 0 or step == budget.warmup + 1
        diagnostics = {}
        if log_step and args.budget in (COMPACT_LOW_LR, FULL_WARMUP):
            diagnostics["module_grad_norms_before_clip"] = module_grad_norms(model)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), budget.clip, error_if_nonfinite=True
        )
        if args.budget == FULL_WARMUP:
            clipped.add_(grad_norm > budget.clip)
        if log_step and args.budget == FULL_WARMUP:
            diagnostics["clip_fraction"] = clipped.item() / (step - last_log)
            clipped.zero_()
            last_log = step
            adapter = model.blocks[1].attn.qkv
            with torch.no_grad():
                delta = adapter.scale * (adapter.up.weight @ adapter.down.weight)
                diagnostics["lora2_delta_qkv"] = delta.view(3, -1).norm(dim=1).tolist()
        opt.step()
        if log_step:
            f, z, d = totals.tolist()
            print(
                json.dumps(
                    {
                        "event": "train",
                        "step": step,
                        "expert_ffn_dropout": model.expert.ffn_dropout.p,
                        "expert_attention_dropout": model.expert.blocks[0].self_attn.dropout,
                        "expert_residual_dropout": model.expert.residual_dropout.p,
                        "lr": [group["lr"] for group in opt.param_groups],
                        "grad_norm_before_clip": float(grad_norm),
                        **diagnostics,
                        "flow": f,
                        "mae": z,
                        "motion": d,
                        "weight": weight,
                        "loss": f + weight * (z + d),
                        "seconds": time.monotonic() - t0,
                    }
                ),
                flush=True,
            )
        if budget.multiscale and step == start + 1 and args.device == "cuda":
            peak = torch.cuda.max_memory_reserved() / 2**30
            print(json.dumps({"event": "memory", "reserved_gib": peak}), flush=True)
            if peak > 22:
                raise RuntimeError("Reduce microbatch before proceeding on this GPU")
        if step == max(300, budget.warmup):
            candidate = calibrate(model, enc, data, opt, budget, args.micro)
            weight = visual_weight(args.budget, candidate)
            print(
                json.dumps(
                    {
                        "event": "loss_weight",
                        "step": step,
                        "candidate": candidate,
                        "applied": weight,
                    }
                ),
                flush=True,
            )
        if step % 250 == 0 or step in (
            1,
            max(300, budget.warmup),
            args.until,
        ):
            save(
                path,
                {
                    "model": model.learned_state(),
                    "optimizer": opt.state_dict(),
                    "config": config,
                    "weight": weight,
                    "step": step,
                },
            )
    if args.budget == FULL_WARMUP:
        # latest.pt is replaced atomically. Keep the corresponding Adam state.
        import os
        archive = args.run / f"resume-{args.until}.pt"
        if not archive.exists():
            os.link(path, archive)
    save(weights, model.learned_state())
    if not args.smoke:
        report = dict(
            event="validation",
            step=args.until,
            sha256=digest(weights),
            config=digest(config_path),
            **validate(
                model,
                enc,
                data,
                args.micro,
                weight,
                data.validation_far(args.run) if budget.multiscale else None,
                budget=budget,
            ),
        )
        print(json.dumps(report), flush=True)
        write_json(args.run / f"validation-{args.until}.json", report)


def main():
    p = argparse.ArgumentParser()
    for arg in ("assets", "prepared", "root", "run"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--budget", choices=BUDGETS, default="rei")
    p.add_argument("--suite", choices=SUITES)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--micro", type=int, default=4)
    p.add_argument("--until", type=int, required=True)
    p.add_argument(
        "--smoke", action="store_true", help="Local mechanics check only, no evaluation"
    )
    args = p.parse_args()
    if args.micro < 1:
        p.error("microbatch must be positive")
    if (
        not args.smoke
        and args.until % 10000
        and args.until != BUDGETS[args.budget].steps
    ):
        p.error("Validate every 10k updates and at the final checkpoint")
    train(args)


if __name__ == "__main__":
    main()
