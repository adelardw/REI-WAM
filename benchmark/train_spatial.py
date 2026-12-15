"""One suite, one fresh REI-WAM. The official 500 starts are never used for selection."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rei_wam import ReiWAM, future_targets
from rei_wam.backbones import load_video
from rei_wam.history import observed_indices
from rei_wam.training import optimizer_for


def memory(cache, names, device):
    bank = []
    for name in names:
        key = hashlib.sha256(name.encode() + b"\0").hexdigest()
        bank.append(torch.from_numpy(np.load(cache / (key + ".npy"))))
    lengths = torch.tensor([v.shape[-2] for v in bank])
    size = int(lengths.max())
    kv = torch.stack([F.pad(v, (0, 0, 0, size - v.shape[-2])) for v in bank])
    mask = torch.arange(size)[None] < lengths[:, None]
    assert kv.shape == (len(names), 12, 2, 2, size, 64) and kv.isfinite().all()
    return kv.to(device), mask.to(device)


class Spatial:
    def __init__(self, path, cache, device):
        d = np.load(path / "spatial.npz")
        n = len(d["states"])
        lengths = d["lengths"]
        assert len(lengths) == 432 and n == 52970 and lengths.sum() == n
        self.rgb = np.memmap(
            path / "rgb.bin", dtype=np.uint8, mode="r", shape=(n, 160, 160, 3)
        )
        self.start = np.repeat(lengths.cumsum() - lengths, lengths)
        self.centers = np.flatnonzero(self.start[:-8] == self.start[8:])
        self.tasks = np.repeat(d["tasks"], lengths)
        self.stats = {}
        for field in ["action", "state"]:
            v = d[field + "s"]
            mean, std = v.mean(0), v.std(0).clip(min=1e-4)
            self.stats[field + "_mean"] = mean.tolist()
            self.stats[field + "_std"] = std.tolist()
            setattr(self, field, (v - mean) / std)
        self.device = device
        names = [
            p["original"]
            for p in json.loads(Path(__file__).with_name("prompts.json").read_text())
        ]
        self.prefix = memory(cache, names, device)

    def batch(self, model, encoder, centers, rng):
        obs = observed_indices(centers, self.start)
        future = centers[:, None] + np.arange(1, 9)
        assert np.all(self.start[centers] == self.start[future[:, -1]])
        # One 90% area crop per clip, shared by all observations and targets.
        frames = torch.as_tensor(
            self.rgb[np.concatenate([obs, future], 1)], device=self.device
        )
        side = round(160 * np.sqrt(0.90))
        crops = [
            f[:, y : y + side, x : x + side]
            for f, (x, y) in zip(frames, rng.integers(0, 161 - side, (len(centers), 2)))
        ]
        x = torch.stack(crops).flatten(0, 1).permute(0, 3, 1, 2).float()
        x = F.interpolate(
            x, size=(160, 160), mode="bilinear", align_corners=False
        ).round()
        x = x.permute(0, 2, 3, 1).reshape(len(centers), 12, 160, 160, 3)
        return {
            "observed": model.observe(x[:, :4]),
            "targets": future_targets(encoder, x[:, 4:]),
            "prefix": tuple(t[self.tasks[centers]] for t in self.prefix),
            "states": torch.as_tensor(self.state[obs], device=self.device),
            "actions": torch.as_tensor(self.action[future - 1], device=self.device),
        }


def save(path, data):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(1912)
    sys.path.insert(0, str(args.assets / "vjepa2"))
    d = Spatial(args.prepared, args.cache, args.device)
    enc = load_video(args.assets / "vision/model.safetensors").to(args.device)
    model = ReiWAM(enc).to(args.device)
    optimizer = optimizer_for(model)
    config = dict(
        dataset="openvla/modified_libero_rlds",
        revision="6ce6aaaaabdbe590b1eef5cd29c0d33f14a08551",
        suite="libero_spatial_no_noops",
        episodes=432,
        windows=len(d.centers),
        seed=1912,
        steps=50000,
        batch=24,
        rank=16,
        alpha=32,
        action_width=256,
        center_crop=152,
        **d.stats,
    )
    args.run.mkdir(parents=True, exist_ok=True)
    path = args.run / "latest.pt"
    start = 0
    if path.exists():
        ck = torch.load(path, map_location="cpu", weights_only=True)
        assert ck["config"] == config
        model.restore(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        start = ck["step"]
    elif (args.run / "config.json").exists():
        assert json.loads((args.run / "config.json").read_text()) == config
    (args.run / "config.json").write_text(json.dumps(config, indent=2))
    t0 = time.monotonic()
    model.train()
    enc.eval()
    for step in range(start + 1, args.until + 1):
        torch.manual_seed(1912 + step)
        rng = np.random.default_rng([1912, step])
        centers = rng.choice(d.centers, 24)
        factor = min(1.0, step / 300) * (
            0.55 + 0.45 * np.cos(np.pi * max(0, step - 300) / 49700)
        )
        for group, peak in zip(optimizer.param_groups, [1e-4, 2.2e-4]):
            group["lr"] = float(peak * factor)
        optimizer.zero_grad(set_to_none=True)
        metrics = torch.zeros(3, device=args.device)
        for ids in np.split(centers, 6):
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=args.device == "cuda"
            ):
                batch = d.batch(model, enc, ids, rng)
                out = model(**batch)
            (out["loss"] / 6).backward()
            metrics += (
                torch.stack(
                    [out[k].detach() for k in ("loss", "flow_mse", "video_mae")]
                )
                / 6
            )
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == start + 1 or step % 50 == 0:
            print(
                json.dumps(
                    {
                        "step": step,
                        "loss": metrics[0].item(),
                        "flow": metrics[1].item(),
                        "video": metrics[2].item(),
                        "seconds": time.monotonic() - t0,
                    }
                ),
                flush=True,
            )
        if step % 250 == 0 or step == args.until:
            weights = model.learned_state()
            if step == args.until:
                save(args.run / f"model-{step}.pt", weights)
            save(
                path,
                {
                    "model": weights,
                    "optimizer": optimizer.state_dict(),
                    "config": config,
                    "step": step,
                },
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ["prepared", "cache", "assets", "run"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--until", type=int, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = p.parse_args()
    assert 1 <= args.until <= 50000
    train(args)
