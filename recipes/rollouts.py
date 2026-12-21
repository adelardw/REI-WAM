"""One matched seeded reset per familiar task for development SR."""

from collections import deque
import hashlib
import json
import random

import numpy as np
import torch

from .data import SUITES
from .simulator import Simulator, rgb_frame, start


def robot_state(obs):
    """Match the export's XYZ, axis-angle and two finger coordinates."""
    quat = np.array(obs["robot0_eef_quat"], dtype=np.float64)
    # LIBERO Spatial stores wrist rotations around +X and can exceed pi.
    # Choose the same quaternion sign instead of folding at pi.
    if quat[0] < 0:
        quat *= -1
    norm = np.linalg.norm(quat[:3])
    angle = 2 * np.arctan2(norm, quat[3])
    rotvec = quat[:3] * (angle / max(norm, 1e-12))
    return np.concatenate((obs["robot0_eef_pos"], rotvec, obs["robot0_gripper_qpos"])).astype(
        np.float32
    )


def observe(obs):
    return np.stack(
        [rgb_frame(obs), rgb_frame(obs, "robot0_eye_in_hand")]
    ), robot_state(obs)


def episode(env, seed, policy, prefix, stats, limit):
    gen = torch.Generator().manual_seed(seed)
    trace = []
    start(env, None, seed, trace.append)
    frames, state = observe(trace[-1])
    fingerprint = hashlib.sha256(frames.tobytes() + state.tobytes()).hexdigest()
    history = deque([(frames, state)] * 4, maxlen=4)
    device = prefix[0].device
    for offset in range(0, limit, 5):
        rgb, states = zip(*history)
        rgb = torch.as_tensor(np.stack(rgb, axis=1)[None], device=device)
        states = (np.stack(states) - stats["state_mean"]) / stats["state_std"]
        noise = torch.randn(1, 8, 7, generator=gen).to(device)
        x = policy.sample(
            policy.observe(rgb),
            prefix,
            torch.as_tensor(states[None], device=device),
            noise=noise,
            steps=5,
        )
        commands = x[0, : min(5, limit - offset)].cpu().numpy()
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


@torch.no_grad()
def evaluate(model, data, assets, out, step, smoke=False):
    model.eval()
    stats = {k: np.asarray(v, dtype=np.float32) for k, v in data.stats.items()}
    dst = out / f"dev-{step}.jsonl"
    rows = []
    sha = None if smoke else hashlib.sha256((out / f"step-{step}.pt").read_bytes()).hexdigest()
    for i, (suite, limit) in enumerate(zip(SUITES, (220, 280, 300, 520))):
        sim = Simulator(assets, out / "cache", suite)
        assert len(sim.tasks) == 10 and set(sim.tasks) == set(data.train[i].names)
        for task, prompt in enumerate(sim.tasks):
            seed = 19120000 + i * 1000 + task * 100
            np.random.seed(seed)
            random.seed(seed)
            env, _ = sim.scene(prompt, wrist=True)
            index = data.index[prompt]
            prefix = tuple(x[index:index+1] for x in data.text)
            try:
                env.env.hard_reset = True
                fp, n, ok = episode(env, seed, model, prefix, stats, 5 if smoke else limit)
            finally:
                env.close()
            if smoke:
                print("Simulator check passed", fp, n, flush=True)
                return
            row = dict(step=step, sha256=sha, suite=suite, task=task, prompt=prompt,
                       seed=seed, initial=fp, steps=n, success=ok, limit=limit, euler=5, execute=5)
            with dst.open("a" if rows else "w") as f:
                print(json.dumps(row), file=f)
            rows.append(row)
    assert len(rows) == 40
    wins = sum(r["success"] for r in rows)
    return dict(successes=wins, trials=40, sr=wins/40, by_suite={
        suite:sum(r["success"] for r in rows if r["suite"] == suite) for suite in SUITES})
