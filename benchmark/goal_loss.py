"""Cross-suite loss on the previously reserved 144 Goal windows. No optimizer."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F
from train_spatial import ROOT, memory

from rei_wam import ReiWAM, future_targets
from rei_wam.backbones import load_video
from rei_wam.history import observed_indices


@torch.inference_mode()
def measure(a):
    torch.set_num_threads(1)
    sys.path.insert(0, str(a.assets / "vjepa2"))
    spec = json.loads((ROOT / "results/predictor/split.json").read_text())["suites"][
        "goal"
    ]
    p = a.assets / "dataset/libero_goal/data/chunk-000/file-000.parquet"
    assert hashlib.sha256(p.read_bytes()).hexdigest() == spec["data_sha256"]
    data = pq.read_table(p)
    start = np.arange(len(data)) - data["frame_index"].to_numpy()
    tasks = data["task_index"].to_numpy()
    ids = np.array(spec["partitions"]["validation"]["fixed_centers"])
    assert (
        len(ids) == 144
        and (tasks[ids] > 0).all()
        and (start[ids] == start[ids + 8]).all()
    )
    kv, valid = memory(
        a.cache, [spec["task_names"][str(i)] for i in range(1, 10)], a.device
    )
    config = json.loads(a.config.read_text())

    def standardize(field, col):
        x = np.stack(data[col].to_numpy())
        return (
            (x - np.array(config[field + "_mean"])) / np.array(config[field + "_std"])
        ).astype("float32")

    states = standardize("state", "observation.state")
    actions = standardize("action", "action")
    frames = np.memmap(a.rgb, dtype="uint8", mode="r", shape=(len(data), 160, 160, 3))
    encoder = load_video(a.assets / "vision/model.safetensors")
    model = ReiWAM(encoder)
    model.restore(torch.load(a.weights, map_location="cpu", weights_only=True))
    encoder.to(a.device).eval()
    model.to(a.device).eval()
    generator = torch.Generator().manual_seed(2027)
    values = []
    for t in np.split(ids, 36):
        obs = observed_indices(t, start)
        action_ids = t[:, None] + np.arange(8)
        text = tasks[t] - 1
        images = frames[np.concatenate((obs, action_ids + 1), axis=1)]
        x = torch.as_tensor(images[:, :, 4:156, 4:156], device=a.device)
        x = F.interpolate(
            x.flatten(0, 1).permute(0, 3, 1, 2).float(),
            size=(160, 160),
            mode="bilinear",
            align_corners=False,
        )
        x = x.round().permute(0, 2, 3, 1).reshape(4, 12, 160, 160, 3)
        out = model(
            model.observe(x[:, :4]),
            (kv[text], valid[text]),
            torch.as_tensor(states[obs], device=a.device),
            future_targets(encoder, x[:, 4:]),
            torch.as_tensor(actions[action_ids], device=a.device),
            noise=torch.randn(4, 8, 7, generator=generator).to(a.device),
            tau=torch.rand(4, generator=generator).to(a.device),
        )
        values.append([float(out[k]) for k in ("loss", "flow_mse", "video_mae")])
    result = dict(
        zip(["loss", "flow_mse", "video_mae"], np.mean(values, axis=0).tolist())
    )
    a.output.write_text(
        json.dumps(dict(suite="Goal transfer", windows=144, **result), allow_nan=False)
    )
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ["config", "weights", "assets", "cache", "rgb", "output"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", default="cuda")
    measure(p.parse_args())
