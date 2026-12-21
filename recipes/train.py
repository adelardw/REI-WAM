"""Fresh dual-camera run on prepared LIBERO RGB streams."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from rei_wam import InstructionReader, ReiWAM
from rei_wam.backbones import load_video
from rei_wam.training import STEPS, WARMUP, INITIAL, PEAK, FLOOR, FIRST_VALIDATION, optimizer_for, train_step, validate_at
from .rollouts import evaluate
from .data import REVISION, SUITES, Windows


def log(event, step, **data):
    print(json.dumps(dict(event=event, step=step, **data), allow_nan=False), flush=True)


def sample(data, step):
    rng = np.random.default_rng([1912, step])
    regular = rng.integers(len(data.rows), size=18)
    pairs = data.pairs[rng.integers(len(data.pairs), size=3)]
    return np.concatenate([regular, pairs.ravel()])


@torch.no_grad()
def validate(model, encoder, data, far, step):
    model.eval()
    n = len(data.ids)
    gen = torch.Generator().manual_seed(2027)
    noise = torch.randn(n, 8, 7, generator=gen).cuda()
    tau = torch.rand(n, generator=gen).cuda()
    sums = {}
    for i in range(0, n, 4):
        rows = np.arange(i, min(i + 4, n))
        with torch.autocast("cuda", torch.bfloat16):
            frames, prefix, states, targets, actions = data.get(rows, encoder, far)
            out = model(model.observe(frames), prefix, states, targets, actions,
                        noise=noise[rows], tau=tau[rows])
        for key, value in out.items():
            sums[key] = sums.get(key, 0) + value.item() * len(rows) / n
    log("validation", step, windows=n, **sums)


def train(root, out, resume, gate=None):
    out.mkdir(exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(0.22)
    torch.manual_seed(1912)
    assets = root / "assets"
    reader = InstructionReader(assets / "internvl3-1b", "cuda")
    data = Windows(root / "source", root / "prepared", SUITES, "cuda", reader)
    del reader
    torch.cuda.empty_cache()
    far = data.validation_far(out)
    encoder = load_video(assets / "vision/model.safetensors").cuda()
    model = ReiWAM(encoder).cuda()
    opt = optimizer_for(model)
    config = dict(seed=1912, revision=REVISION, suites=list(SUITES), stats=data.stats,
                  validation=data.ids.tolist(), batch=24, steps=STEPS, warmup=WARMUP, initial=INITIAL, peak=PEAK, floor=FLOOR, first_validation=FIRST_VALIDATION,
                  trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
    start = 0
    if resume:
        ck = torch.load(resume, map_location="cpu", weights_only=True)
        assert ck["config"] == config
        model.restore(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        torch.cuda.set_rng_state(ck["rng"])
        torch.set_rng_state(ck["cpu_rng"])
        start = ck["step"]
    else:
        with (out / "config.json").open("x") as f:
            json.dump(config, f)
    log("ready", start, windows=len(data.rows), trainable=config["trainable"])
    with torch.random.fork_rng(devices=[0]):
        evaluate(model, data, assets, out, start, smoke=True)
    if gate is not None:
        log("waiting_for_start", start)
        while not gate.exists():
            time.sleep(1)
    begin = time.monotonic()
    for step in range(start + 1, STEPS + 1):
        metrics = {}
        with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
            batch = data.get(sample(data, step), encoder)
            loss = train_step(model, opt, step, *batch, metrics=metrics)
        if step <= start + 5 or step % 25 == 0:
            log("train", step, loss=loss, **metrics,
                lr=[g["lr"] for g in opt.param_groups],
                peak_mib=torch.cuda.max_memory_reserved() // 2**20,
                seconds=time.monotonic() - begin)
        validate_now = validate_at(step)
        if step == 1 or step % 500 == 0:
            dst = out / (f"step-{step}.pt" if validate_now else "latest.pt")
            tmp = out / "checkpoint.tmp"
            torch.save(dict(model=model.learned_state(), optimizer=opt.state_dict(),
                            config=config, step=step, rng=torch.cuda.get_rng_state(),
                            cpu_rng=torch.get_rng_state()), tmp)
            tmp.replace(dst)
        if validate_now:
            validate(model, encoder, data, far, step)
            with torch.random.fork_rng(devices=[0]):
                log("dev", step, **evaluate(model, data, assets, out, step))
    log("complete", STEPS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--gate", type=Path, help="Wait for this file after preflight")
    args = parser.parse_args()
    train(args.root, args.out, args.resume, args.gate)
