"""Evaluate the policy on matched starts. Report only complete cohorts."""

import argparse
import hashlib
import json
import random
from collections import defaultdict, deque
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from benchmark.rollout import Simulator, rgb_frame, start
from rei_wam.history import robot_state

from .data import SUITES, Episodes, digest, memory
from .integrity import VIDEO_SHA, check_weights, read_trials, write_json
from .protocol import BUDGETS, PROTOCOLS
from .train import load


def observe(obs):
    return np.stack(
        [rgb_frame(obs), rgb_frame(obs, "robot0_eye_in_hand")]
    ), robot_state(obs)


def episode(env, initial, seed, policy, prefix, stats, protocol, limit, reverse=False):
    gen = torch.Generator().manual_seed(seed)
    trace = []
    start(env, initial, seed, trace.append)
    frames, state = observe(trace[-1])
    fingerprint = hashlib.sha256(frames.tobytes() + state.tobytes()).hexdigest()
    history = deque([(frames, state)] * 4, maxlen=4)
    device = prefix[0].device
    for offset in range(0, limit, protocol.execute):
        rgb, states = zip(*history)
        rgb = torch.as_tensor(np.stack(rgb, axis=1)[None], device=device)
        states = (np.stack(states) - stats["state_mean"]) / stats["state_std"]
        noise = torch.randn(1, 8, 7, generator=gen).to(device)
        x = policy.sample(
            rgb,
            prefix,
            torch.as_tensor(states[None], device=device),
            noise,
            steps=protocol.euler,
            reverse=reverse,
        )
        commands = x[0, : min(protocol.execute, limit - offset)].cpu().numpy()
        commands = commands * stats["action_std"] + stats["action_mean"]
        if not np.isfinite(commands).all():
            raise ValueError("Nonfinite action")
        # Export uses 1 for open, simulator uses -1.
        commands[:, 6] = np.where(commands[:, 6] > 0.5, -1, 1)
        for i, a in enumerate(commands.clip(-1, 1)):
            obs, _, done, _ = env.step(a)
            if env.check_success():
                return fingerprint, offset + i + 1, True
            if done:
                raise RuntimeError("Unexpected termination")
            history.append(observe(obs))
    return fingerprint, limit, False


def trials(suite, names, protocol_name):
    spec = PROTOCOLS[protocol_name]
    extras = json.loads(Path(__file__).with_name("paraphrases.json").read_text())
    original = json.loads(
        (Path(__file__).parents[1] / "benchmark/prompts.json").read_text()
    )
    rewrites = {p["original"]: extras[str(i)] for i, p in enumerate(original)}
    for task, text in enumerate(names):
        variants = {"original": text}
        if protocol_name == "language":
            a, b = rewrites[text]
            variants.update(rewrite1=a, rewrite2=b)
        for index in range(spec.trials):
            for variant, prompt in variants.items():
                yield {
                    "suite": suite,
                    "task": task,
                    "canonical": text,
                    "index": index,
                    "seed": spec.noise_seed(suite, task, index),
                    "variant": variant,
                    "prompt": prompt,
                }


def key(row):
    return row["suite"], row["task"], row["index"], row["variant"]


def check(rows, expected):
    seen = {}
    starts = {}
    for row in rows:
        k = key(row)
        if (
            k in seen
            or k not in expected
            or any(row[n] != v for n, v in expected[k].items())
        ):
            raise ValueError("Duplicate or incompatible result")
        if type(row["success"]) is not bool or not 1 <= row["steps"] <= row["limit"]:
            raise ValueError("Invalid trial")
        if starts.setdefault(k[:3], row["initial"]) != row["initial"]:
            raise ValueError("Unmatched starts")
        seen[k] = row
    return seen


def report(rows, expected):
    seen = check(rows, expected)
    if set(seen) != set(expected):
        raise ValueError("Incomplete trial cohort")
    totals = defaultdict(list)
    paired = defaultdict(list)
    for k, r in seen.items():
        totals[(r["suite"], r["variant"])].append(r["success"])
        paired[k[:3]].append(r["success"])
    summary = {
        f"{s}/{v}": {"successes": sum(y), "trials": len(y), "rate": sum(y) / len(y)}
        for (s, v), y in totals.items()
    }
    means = [z["rate"] for k, z in summary.items() if k.endswith("/original")]
    if len(means) == 4:
        summary["four_suite_mean"] = sum(means) / 4
    if len(paired) < len(rows):
        summary["all_wordings"] = sum(all(v) for v in paired.values()) / len(paired)
    return summary


@torch.inference_mode()
def evaluate(args):
    config = json.loads((args.run / "config.json").read_text())
    args.budget = config["budget"]
    multi = BUDGETS[args.budget].multiscale
    if config["architecture"] != ("static-z384-multiscale" if multi else "static-z384-dual"):
        raise ValueError("Expected new two-camera policy")
    spec = PROTOCOLS[args.protocol]
    suites = config["suites"]
    if args.protocol == "language":
        if SUITES[0] not in suites:
            raise ValueError("Language evaluation is for Spatial")
        suites = [SUITES[0]]
    checkpoint = args.run / f"model-{args.step}.pt"
    sha = check_weights(args.run, args.step)
    if digest(args.assets / "vision/model.safetensors") != VIDEO_SHA:
        raise ValueError("Unexpected V-JEPA weights")
    _, policy = load(args)
    policy.restore(torch.load(checkpoint, map_location="cpu", weights_only=True))
    policy.eval()
    stats = {
        k: np.asarray(config[k], dtype=np.float32)
        for k in ("action_mean", "action_std", "state_mean", "state_std")
    }
    name = f"{args.protocol}-{args.step}" + ("-reversed" if args.reverse else "")
    output = args.run / f"{name}.jsonl"
    signature = {
        "sha256": sha,
        "config": digest(args.run / "config.json"),
        "device": args.device,
        "protocol": args.protocol,
        "execute": spec.execute,
        "euler": spec.euler,
        "supplied": spec.supplied,
        "reverse": args.reverse,
        "step": args.step,
    }
    schedule = []
    sims = {}
    for suite in suites:
        envs = Simulator(args.assets, args.run / "cache", suite)
        sims[suite] = envs
        names = list(envs.tasks)
        if len(names) != 10 or set(names) != set(Episodes(args.root / suite).names):
            raise ValueError(f"{suite} simulator and dataset task names disagree")
        schedule.extend(
            dict(**row, **signature, limit=spec.horizon(suite))
            for row in trials(suite, names, args.protocol)
        )
    expected = {key(r): r for r in schedule}
    texts = list(dict.fromkeys(r["prompt"] for r in schedule))
    if multi:
        from rei_wam.internvl import WEIGHTS, InstructionReader

        path = args.assets / "internvl3-1b"
        if config["vlm"] != WEIGHTS or digest(path / "model.safetensors") != WEIGHTS:
            raise ValueError("Wrong language backbone")
        kv, mask = InstructionReader(path, args.device).prefill(texts)
    else:
        kv, mask = memory(args.prepared / "text", texts, args.device)
    prefixes = {t: (kv[i : i + 1], mask[i : i + 1]) for i, t in enumerate(texts)}
    rows = read_trials(output)
    done = check(rows, expected)
    for item in schedule:
        k = key(item)
        if k in done:
            continue
        seed = item["seed"]
        np.random.seed(seed)
        random.seed(seed)
        env, states = sims[item["suite"]].scene(item["canonical"], wrist=True)
        try:
            env.env.hard_reset = not spec.supplied
            initial = states[item["index"]] if spec.supplied else None
            fp, n, ok = episode(
                env,
                initial,
                seed,
                policy,
                prefixes[item["prompt"]],
                stats,
                spec,
                item["limit"],
                args.reverse,
            )
        finally:
            env.close()
        if k[-1] != "original" and done[(*k[:3], "original")]["initial"] != fp:
            raise ValueError("Initial state changed across prompts")
        row = dict(**item, initial=fp, success=bool(ok), steps=n)
        with output.open("a") as f:
            print(json.dumps(row), file=f)
        rows.append(row)
        done[k] = row
        print(name, len(rows), "/", len(schedule), k, n, ok, flush=True)
    stats = dict(**signature, settings=asdict(spec), scores=report(rows, expected))
    write_json(args.run / f"{name}.json", stats)
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("assets", "prepared", "root", "run"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--protocol", choices=PROTOCOLS, required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cuda")
    p.add_argument("--reverse", action="store_true")
    evaluate(p.parse_args())
