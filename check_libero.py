"""One real, aligned LIBERO-Spatial window. No optimizer or weight updates."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from rei_wam import InstructionReader, ReiWAM, future_targets
from rei_wam.backbones import load_video


def read_video(root, camera, count):
    path = root / f"videos/observation.images.{camera}/chunk-000/file-000.mp4"
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(path), "-frames:v", str(count),
        "-vf", "scale=160:160:flags=bilinear", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"
    ])
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(count, 160, 160, 3)


def check(assets):
    torch.manual_seed(7)
    torch.set_num_threads(4)
    root = assets / "dataset/libero_spatial"
    data = pq.read_table(root / "data/chunk-000/file-000.parquet")
    rows = data.slice(0, 68)
    assert rows.num_rows == 68 and len(set(rows["episode_index"].to_pylist())) == 1
    assert rows["frame_index"].to_pylist() == list(range(68))
    tasks = pq.read_table(root / "meta/tasks.parquet")
    idx = tasks["task_index"].to_pylist().index(rows["task_index"][0].as_py())
    prompt = tasks["__index_level_0__"][idx].as_py()
    main = read_video(root, "image", 68)
    wrist = read_video(root, "wrist_image", 4)
    frames = torch.stack((main[:4], wrist))[None]
    # Keep the checked episode out of the smoke-test normalization statistics.
    def standardized(column, window):
        values = torch.from_numpy(np.stack(data[column].to_numpy())).float()
        reference = values[torch.tensor(data["episode_index"].to_numpy() != rows["episode_index"][0].as_py())]
        return ((values[window] - reference.mean(0)) / reference.std(0).clamp_min(1e-4))[None]

    states = standardized("observation.state", slice(0, 4))
    actions = standardized("action", slice(3, 11))
    encoder = load_video(assets / "vision/model.safetensors")
    policy = ReiWAM(encoder)
    reader = InstructionReader(assets / "internvl3-1b", "cpu")
    assert not any(p.requires_grad for p in reader.model.parameters())
    prefix = reader.prefill([prompt])
    image_prefix = reader.prefill([prompt], rgb=frames[:, 0, -1])
    assert torch.equal(prefix[1], image_prefix[1])
    assert prefix[0].shape == image_prefix[0].shape == (1, 12, 2, 2, prefix[1].size(1), 64)
    assert torch.isfinite(image_prefix[0]).all() and not torch.equal(prefix[0], image_prefix[0])
    del reader
    targets = future_targets(encoder, main[None, 4:], [64])
    observed = policy.observe(frames)
    losses = policy(observed, prefix, states, targets, actions)
    losses["loss"].backward()
    for p in policy.parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all()
    assert policy.wrist.grad.norm() > 0 and policy.future_query.grad.norm() > 0
    policy.eval()
    with torch.no_grad():
        _, future = policy.trajectory(observed, prefix, states)
        changed = observed.clone()
        changed[:, 1] = 0
        _, ablated = policy.trajectory(changed, prefix, states)
        assert not torch.allclose(future, ablated)
        for n, cache in ((1, image_prefix), (5, prefix)):
            out = policy.sample(observed, cache, states, steps=n)
            assert out.shape == (1, 8, 7) and torch.isfinite(out).all()
    print("Passed dual-camera forward, backward, wrist sensitivity and both samplers.")


if __name__ == "__main__":
    check(Path(sys.argv[1] if len(sys.argv) > 1 else "assets"))
