"""Read-only paired validation. Run from each archived code directory."""

import gc
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from recipes import batches
from recipes.train import BUDGETS, Windows, digest, draw_time, load, mixed

run, assets, root, prepared, out = map(Path, sys.argv[1:6])
out.mkdir(exist_ok=True, parents=True)
cfg = json.loads((run / "config.json").read_text())
budget = BUDGETS[cfg["budget"]]
assert cfg["architecture"].startswith("static")
multi = getattr(budget, "multiscale", False)
device = "cuda"
N = 16
M = 4
torch.set_num_threads(2)


def save(p, r):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(r, allow_nan=False) + "\n")
    tmp.replace(p)


def checkpoints():
    rows = {}
    for path in sorted(run.glob("model-*.pt")):
        step = int(path.stem.split("-")[1])
        meta = run / f"validation-{step}.json"
        if not meta.exists():
            continue
        v = json.loads(meta.read_text())
        assert v["config"] == digest(run / "config.json") and v["sha256"] == digest(
            path
        )
        rows[step] = (path, v["weight"], v["sha256"])
    return rows


@torch.inference_mode()
def main():
    rows = checkpoints()
    print("steps", sorted(rows), flush=True)
    if all((out / f"{k}.json").exists() for k in rows):
        return
    args = SimpleNamespace(device=device, budget=cfg["budget"], assets=assets)
    if multi:
        from rei_wam.internvl import WEIGHTS, InstructionReader

        assert cfg["vlm"] == WEIGHTS
        reader = InstructionReader(assets / "internvl3-1b", device)
        data = Windows(root, prepared, cfg["suites"], device, reader)
        data.reader = None
        del reader
        gc.collect()
        torch.cuda.empty_cache()
        pairs, valid = zip(*(batches.far_indices(data.val.start, c) for c in data.ids))
        unique, inverse = np.unique(
            np.concatenate(pairs).flatten(), return_inverse=True
        )
        valid = np.stack(valid)
        pos = np.zeros((*valid.shape, 2), dtype=np.int64)
        pos[valid] = inverse.reshape(-1, 2)
        assert valid.sum(0).tolist() == [122, 103, 69]
        rgb = np.memmap(run / "validation-far.rgb", mode="r", dtype="uint8").reshape(
            len(unique), 160, 160, 3
        )
    else:
        data = Windows(root, prepared, cfg["suites"], device)
    n = len(data.ids)
    assert n == 128
    for key in ("action_mean", "action_std", "state_mean", "state_std"):
        np.testing.assert_allclose(data.stats[key], cfg[key], rtol=1e-5, atol=1e-6)
    enc, m = load(args)
    enc.eval()
    m.eval()
    draws = []
    for seed in range(2027, 2027 + N):
        gen = torch.Generator().manual_seed(seed)
        noise = torch.randn(n, 8, 7, generator=gen)
        tau = draw_time(replace(budget, batch=n), gen)
        draws.append((noise.to(device), tau.to(device)))
    chunks = []
    for i in range(0, n, M):
        ids = np.arange(i, i + M)
        with mixed(device):
            b = data.get(ids, enc, validation=True)
            if multi:
                mask = torch.as_tensor(valid[ids], device=device)
                frames = torch.as_tensor(rgb[pos[ids][valid[ids]]], device=device)
                y = batches.far_targets(enc, frames, mask)
                b["targets"] = (b["targets"], y, mask)
            chunks.append((ids, b))
    print("data ready", flush=True)
    for step, (src, w, sha) in sorted(rows.items()):
        dst = out / f"{step}.json"
        if dst.exists():
            continue
        m.restore(torch.load(src, map_location="cpu", weights_only=True))
        m.eval()
        results = []
        for ids, b in chunks:
            with mixed(device):
                h = m.prepare(b["frames"], b["prefix"], b["states"])
                vs = []
                for noise, tau in draws:
                    f, vis = m.losses(
                        h, b["states"], b["actions"], b["targets"], noise[ids], tau[ids]
                    )
                    vs.append(torch.cat((f[:, None], vis), dim=1))
                results.append(torch.stack(vs).float().cpu())
        a = torch.cat(results, 1).double().numpy()
        assert a.shape == (N, n, 3) and np.isfinite(a).all()
        f, z, d = a.mean((0, 1))
        task = data.val.task[data.ids]
        bytask = np.stack([a[:, task == k].mean((0, 1)) for k in np.unique(task)])
        stats = {
            "step": step,
            "weight": w,
            "flow": f,
            "visual_mae": z,
            "motion": d,
            "loss": f + w * (z + d),
            "flow_single": a[0, :, 0].mean(),
            "loss_single": a[0, :, 0].mean() + w * a[0, :, 1:].sum(1).mean(),
            "checkpoint": sha,
            "window_count": n,
            "draws": N,
            "task_means": bytask.tolist(),
            "task_counts": np.unique(task, return_counts=True)[1].tolist(),
            "task_ids": np.unique(task).tolist(),
            "per_seed": a.mean(1).tolist(),
            "time": budget.time,
            "seed": 2027,
            "budget": cfg["budget"],
            "peak_MiB": torch.cuda.max_memory_allocated() // 2**20,
        }
        save(dst, stats)
        print(
            step,
            "flow",
            f,
            "loss",
            stats["loss"],
            "peak",
            stats["peak_MiB"],
            flush=True,
        )


main()
