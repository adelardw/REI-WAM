"""Paired prompt tests on fresh resets, or official Spatial initial states."""

import argparse
import hashlib
import json
import random
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch
from rollout import Simulator, rgb_frame, start

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rei_wam import ReiWAM
from rei_wam.backbones import load_text, load_video
from rei_wam.history import robot_state


def prefixes(assets, prompts, device, cache=None):
    texts = list(dict.fromkeys(t for row in prompts for t in row.values()))
    if cache:
        from train_spatial import memory

        kv, mask = memory(cache, texts, device)
    else:
        qwen_dir = assets / "qwen"
        qwen, tokenizer = load_text(
            qwen_dir if qwen_dir.exists() else assets / "qwen25-05b-instruct"
        )
        kv, mask = ReiWAM.prefix(qwen, tokenizer, texts)
    if not torch.isfinite(kv).all() or not mask.any(1).all():
        raise ValueError("Invalid text memory")
    return {
        t: (kv[i : i + 1].to(device), mask[i : i + 1].to(device))
        for i, t in enumerate(texts)
    }


def episode(env, state, seed, model, stats, prefix):
    device = prefix[0].device
    gen = torch.Generator().manual_seed(seed)
    trace = []
    image = start(env, state, seed, trace.append)[-1]
    obs = trace[-1]
    fingerprint = hashlib.sha256(image.tobytes()).hexdigest()
    history = deque([(image, robot_state(obs))] * 4, maxlen=4)
    for offset in range(0, 220, 4):
        frames, states = map(np.stack, zip(*history))
        states = (states - stats["state_mean"]) / stats["state_std"]
        frames = torch.as_tensor(frames, device=device)
        if "center_crop" in stats:
            side = stats["center_crop"]
            a = (160 - side) // 2
            crop = frames[:, a : a + side, a : a + side].permute(0, 3, 1, 2).float()
            frames = (
                torch.nn.functional.interpolate(
                    crop, size=(160, 160), mode="bilinear", align_corners=False
                )
                .round()
                .permute(0, 2, 3, 1)
            )
        z = model.observe(frames[None])
        noise = torch.randn(1, 8, 7, generator=gen).to(device)
        y = model.sample(
            z, prefix, torch.as_tensor(states[None], device=device), noise=noise
        )
        commands = y[0, :4].cpu().numpy() * stats["action_std"] + stats["action_mean"]
        if not np.isfinite(commands).all():
            raise ValueError("Nonfinite actions")
        commands[:, 6] = np.where(commands[:, 6] > 0.5, -1, 1)
        for j, a in enumerate(commands.clip(-1, 1)):
            obs, _, terminal, _ = env.step(a)
            if env.check_success():
                return fingerprint, offset + j + 1, True
            if terminal:
                raise RuntimeError("Unexpected termination")
            history.append((rgb_frame(obs), robot_state(obs)))
    return fingerprint, 220, False


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    assets = args.assets.resolve()
    sys.path.insert(0, str(assets / "vjepa2"))
    config = json.loads(args.config.read_text())
    stats = {
        k: np.asarray(config[k], dtype=np.float32)
        for k in ["action_mean", "action_std", "state_mean", "state_std"]
    }
    prompts = json.loads(Path(__file__).with_name("prompts.json").read_text())
    if "center_crop" in config:
        stats["center_crop"] = config["center_crop"]
    if args.official or args.development:
        prompts = [{"original": p["original"]} for p in prompts]
    sha = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    model = ReiWAM(load_video(assets / "vision/model.safetensors"))
    model.restore(torch.load(args.weights, map_location="cpu", weights_only=True))
    model.to(args.device).eval()
    memory = prefixes(assets, prompts, args.device, args.cache)
    print(args.device, sha, len(memory), "instructions", flush=True)
    sim = Simulator(assets, args.output.parent / "cache")
    old = {}
    if args.output.exists():
        for line in args.output.read_text().splitlines():
            r = json.loads(line)
            assert (
                r["sha256"] == sha
                and r["official"] == args.official
                and r["device"] == args.device
            )
            assert r["prompt"] == prompts[r["task"]][r["variant"]]
            old[r["task"], r["seed"], r["variant"]] = r
    for task, row in enumerate(prompts):
        for i in range(50 if args.official else 5):
            seed = args.seed + 100 * task + i
            initial = None
            for variant, prompt in row.items():
                key = (task, seed, variant)
                if key not in old:
                    # Recreate the simulator so controller and drawer state cannot leak.
                    np.random.seed(seed)
                    random.seed(seed)
                    env, states = sim.scene(row["original"])
                    try:
                        env.env.hard_reset = not args.official
                        state = states[i] if args.official else None
                        fp, steps, ok = episode(
                            env, state, seed, model, stats, memory[prompt]
                        )
                    finally:
                        env.close()
                    r = {
                        "task": task,
                        "index": i,
                        "seed": seed,
                        "variant": variant,
                        "prompt": prompt,
                        "initial_rgb": fp,
                        "success": ok,
                        "steps": steps,
                        "sha256": sha,
                        "official": args.official,
                        "device": args.device,
                    }
                    if initial and fp != initial:
                        raise ValueError("Unmatched initial observation")
                    with args.output.open("a") as f:
                        print(json.dumps(r), file=f)
                    old[key] = r
                    print(task, i, variant, ok, steps, flush=True)
                fp = old[key]["initial_rgb"]
                assert initial is None or initial == fp
                initial = fp
    expected = 500 if args.official else 50 if args.development else 150
    if len(old) != expected:
        raise ValueError("Incomplete evaluation or mixed seeds")
    print(
        "Completed",
        len(old),
        "trials, successes",
        sum(int(r["success"]) for r in old.values()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ["assets", "config", "weights", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=8042517)
    parser.add_argument("--cache", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--official", action="store_true")
    mode.add_argument("--development", action="store_true")
    run(parser.parse_args())
