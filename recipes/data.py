"""Pinned LeRobot v3 episodes, chronological history and disjoint validation."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from rei_wam.history import observed_indices

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
COUNTS = dict(zip(SUITES, [432, 454, 428, 379]))
HELD = "libero_90"
VIEWS = ("image", "wrist_image")
REVISION = "e5907374380b8f96511957e6ba5582be52a1e179"
MANIFEST = json.loads(Path(__file__).with_name("dataset.json").read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_table(path, kind):
    files = sorted((path / kind).glob("chunk-*/*.parquet"))
    if path.name == HELD:
        files = files[:1]
    return pq.read_table([str(f) for f in files])


class Episodes:
    def __init__(self, path):
        self.name = path.name
        d = read_table(path, "data")
        meta = read_table(path, "meta/episodes")
        t = pq.read_table(path / "meta/tasks.parquet")
        tasks = dict(
            zip(t["task_index"].to_pylist(), t["__index_level_0__"].to_pylist())
        )
        self.names = [tasks[i] for i in range(len(tasks))]
        self.lengths = meta["length"].to_numpy()
        self.n = int(self.lengths.sum())
        starts = self.lengths.cumsum() - self.lengths
        self.start = np.repeat(starts, self.lengths)
        self.task = d["task_index"].to_numpy()
        self.state = np.stack(d["observation.state"].to_numpy())
        self.action = np.stack(d["action"].to_numpy())
        self.centers = np.flatnonzero(self.start[:-8] == self.start[8:])
        # dav1d drops wrist frame 10053 in the pinned Goal shard. Exclude every
        # history that touches it even if a different decoder reconstructs it.
        if self.name == "libero_goal":
            self.centers = self.centers[(self.centers < 10053) | (self.centers > 10056)]
        if self.name != HELD:
            assert len(starts) == COUNTS[self.name] and len(self.names) == 10
            assert set(self.task) == set(range(10))
        assert np.all(self.lengths > 8)
        assert np.array_equal(d["index"].to_numpy(), np.arange(self.n))
        assert np.array_equal(
            d["episode_index"].to_numpy(),
            np.repeat(meta["episode_index"].to_numpy(), self.lengths),
        )
        assert np.array_equal(
            d["frame_index"].to_numpy(), np.arange(self.n) - self.start
        )
        assert np.array_equal(starts, meta["dataset_from_index"].to_numpy())
        assert np.array_equal(self.task, self.task[self.start])
        assert self.action.shape == (self.n, 7) and self.state.shape == (self.n, 8)
        assert np.isin(self.action[:, 6], [0, 1]).all()
        assert np.isfinite(self.action).all() and np.isfinite(self.state).all()
        # The two views change MP4 shards on different episode boundaries.
        self.videos = {}
        for camera in VIEWS:
            col = f"videos/observation.images.{camera}"
            index = meta[col + "/file_index"].to_numpy()
            offsets = meta[col + "/from_timestamp"].to_numpy() * 20
            ends = meta[col + "/to_timestamp"].to_numpy() * 20
            assert (meta[col + "/chunk_index"].to_numpy() == 0).all()
            assert np.all(np.diff(index) >= 0)
            np.testing.assert_allclose(ends - offsets, self.lengths, atol=1e-4)
            self.videos[camera] = []
            for i in np.unique(index):
                group = index == i
                local = starts[group]
                np.testing.assert_allclose(offsets[group], local - local[0], atol=1e-4)
                src = path / col / "chunk-000" / f"file-{i:03}.mp4"
                self.videos[camera].append((src, int(self.lengths[group].sum())))

    def validation(self, excluded):
        starts = self.lengths.cumsum() - self.lengths
        usable = [i for i in starts if self.names[self.task[i]] not in excluded]
        rng = np.random.default_rng(2027)
        rows = np.sort(rng.choice(usable, 128, replace=False))
        lengths = self.lengths[np.searchsorted(starts, rows)]
        return rows + rng.integers(0, lengths - 8)

    def indices(self, centers):
        hist = observed_indices(centers, self.start)
        future = centers[:, None] + np.arange(1, 9)
        if not np.array_equal(self.start[centers], self.start[future[:, -1]]):
            raise ValueError("Future crosses an episode boundary")
        return hist, future


def normalization(episodes):
    stats = {}
    for key in ("state", "action"):
        x = np.concatenate([getattr(d, key) for d in episodes])
        stats[key + "_mean"] = x.mean(0).tolist()
        stats[key + "_std"] = x.std(0).clip(min=1e-4).tolist()
    return stats


def cache_key(text):
    return hashlib.sha256(text.encode() + b"\0").hexdigest() + ".npy"


def memory(cache, names, device):
    bank = [torch.from_numpy(np.load(cache / cache_key(text))) for text in names]
    lengths = torch.tensor([v.shape[-2] for v in bank])
    size = int(lengths.max())
    kv = torch.stack(
        [torch.nn.functional.pad(v, (0, 0, 0, size - v.shape[-2])) for v in bank]
    )
    assert kv.shape == (len(names), 12, 2, 2, size, 64) and kv.isfinite().all()
    return kv.to(device), (torch.arange(size)[None] < lengths[:, None]).to(device)


def storage(path, suite, view):
    return path / f"{suite}-{view}.rgb"


def validation_centers(root):
    train = {s for name in SUITES for s in Episodes(root / name).names}
    val = Episodes(root / HELD)
    return val, val.validation(train)
