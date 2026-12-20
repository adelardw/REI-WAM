"""Pinned LeRobot episodes and disjoint validation windows."""

import subprocess

import numpy as np
import pyarrow.parquet as pq
import torch

from rei_wam.grid import FAR
from rei_wam.model import pixels
from .matching import pair_pool


SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
COUNTS = dict(zip(SUITES, [432, 454, 428, 379]))
HELD = "libero_90"
VIEWS = ("image", "wrist_image")
REVISION = "e5907374380b8f96511957e6ba5582be52a1e179"


def observed_indices(centers, episode_starts):
    """Reuse the first observation when less than four frames are available."""
    centers = np.asarray(centers)
    return np.maximum(centers[:, None] + np.arange(-3, 1), episode_starts[centers, None])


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


def storage(path, suite, view):
    return path / f"{suite}-{view}.rgb"


def validation_centers(root):
    train = {s for name in SUITES for s in Episodes(root / name).names}
    val = Episodes(root / HELD)
    return val, val.validation(train)


def decode(sources, dst, take):
    expected = len(take) * 160 * 160 * 3
    if dst.exists():
        if dst.stat().st_size != expected:
            raise ValueError(f"Wrong cache size for {dst}")
        return
    tmp = dst.with_suffix(".partial")
    with tmp.open("wb") as stream:
        for path, count in sources:
            cmd = [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-threads",
                "3",
                "-i",
                str(path),
                "-map",
                "0:v:0",
                "-vf",
                "scale=160:160:flags=bilinear",
                "-threads",
                "2",
                "-fps_mode",
                "passthrough",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ]
            if len(take):
                # The validation sample only needs 12 frames per selected episode.
                assert len(sources) == 1
                cmd[-1:-1] = ["-frames:v", str(int(max(take)) + 1)]
                with subprocess.Popen(cmd, stdout=subprocess.PIPE) as pipe:
                    for start in range(0, int(max(take)) + 1, 128):
                        ids = take[(take >= start) & (take < start + 128)] - start
                        buf = pipe.stdout.read(128 * 160 * 160 * 3)
                        img = np.frombuffer(buf, np.uint8).reshape(-1, 160, 160, 3)
                        stream.write(img[ids].tobytes())
                    if pipe.wait():
                        raise RuntimeError(f"Error decoding {path}")
    if tmp.stat().st_size != expected:
        raise ValueError(f"Truncated {dst}")
    tmp.replace(dst)
    print(dst.name, expected, flush=True)


def far_indices(start, center):
    ends = center + np.asarray(FAR)
    valid = (ends < len(start)) & (
        start[ends.clip(max=len(start) - 1)] == start[center]
    )
    return np.stack((ends[valid] - 1, ends[valid]), 1), valid


@torch.no_grad()
def far_targets(encoder, rgb, valid):
    # Only genuine within-episode pairs enter the frozen target encoder.
    y = torch.zeros((*valid.shape, 25, 768), device=valid.device)
    if rgb.numel():
        z = torch.nn.functional.layer_norm(torch.cat([encoder.eval()(pixels(x)) for x in rgb.split(24)]), (768,)).float()
        y[valid] = z.reshape(-1, 5, 2, 5, 2, 768).mean((2, 4)).flatten(1, 2)
    return y


def open_rgb(prepared, name, n):
    maps = []
    for view in VIEWS:
        path = storage(prepared, name, view)
        if path.stat().st_size != n * 160 * 160 * 3:
            raise ValueError(f"Truncated RGB cache {path}")
        maps.append(np.memmap(path, dtype=np.uint8, mode="r", shape=(n, 160, 160, 3)))
    return maps


class Windows:
    def __init__(self, root, prepared, suites, device, reader):
        self.device = device
        self.train = [Episodes(root / s) for s in suites]
        self.stats = normalization(self.train)
        self.val, self.ids = validation_centers(root)
        self.val_rgb = open_rgb(prepared, HELD, 12 * len(self.ids))
        self.frames = [open_rgb(prepared, d.name, d.n) for d in self.train]
        self.rows = np.concatenate(
            [
                np.stack((np.full_like(d.centers, i), d.centers), 1)
                for i, d in enumerate(self.train)
            ]
        )
        labels = [s for d in self.train for s in d.names]
        labels.extend(self.val.names[i] for i in np.unique(self.val.task[self.ids]))
        self.text = reader.prefill(labels)
        self.pairs = pair_pool(self)
        self.index = {s: i for i, s in enumerate(labels)}
        if len(labels) != len(self.index):
            raise ValueError("Duplicated task across splits")

    def validation_far(self, run):
        """Keep validation labels in their own file, separate from policy inputs."""

        rows = [far_indices(self.val.start, c) for c in self.ids]
        pairs, valid = zip(*rows)
        unique, inverse = np.unique(
            np.concatenate(pairs).flatten(), return_inverse=True
        )
        dst = run / "validation-far.rgb"
        decode(self.val.videos[VIEWS[0]], dst, unique)
        rgb = np.memmap(dst, dtype=np.uint8, mode="r", shape=(len(unique), 160, 160, 3))
        valid = np.stack(valid)
        indices = np.zeros((*valid.shape, 2), dtype=np.int64)
        indices[valid] = inverse.reshape(-1, 2)
        return rgb, indices, valid

    @torch.no_grad()
    def get(self, rows, encoder, far=None):
        frames, states, actions, labels, near, distant, masks = [], [], [], [], [], [], []
        for row in rows:
            if far is not None:
                d = self.val
                center = self.ids[row]
                main, wrist = (x.reshape(-1, 12, 160, 160, 3)[row] for x in self.val_rgb)
                frames.append(np.stack([main[:4], wrist[:4]]))
                near.append(main[4:])
                rgb, indices, valid = far
                masks.append(valid[row])
                distant.append(rgb[indices[row][valid[row]]])
            else:
                i, center = self.rows[row]
                d = self.train[i]
                a, b = self.frames[i]
                history, future = d.indices(np.array([center]))
                frames.append(np.stack([a[history[0]], b[history[0]]]))
                near.append(a[future[0]])
                indices, valid = far_indices(d.start, center)
                masks.append(valid)
                distant.append(a[indices])
            hist, future = d.indices(np.array([center]))
            states.append(d.state[hist[0]])
            actions.append(d.action[future[0] - 1])
            labels.append(self.index[d.names[d.task[center]]])

        def array(x):
            return torch.as_tensor(np.stack(x), device=self.device)

        def normalize(x, name):
            x = array(x)
            return (x - x.new_tensor(self.stats[name + "_mean"])) / x.new_tensor(
                self.stats[name + "_std"]
            )

        kv, mask = (t[labels] for t in self.text)
        valid = array(masks)
        rgb = torch.as_tensor(np.concatenate(distant), device=self.device)
        y = far_targets(encoder, rgb, valid)
        pairs = array(near).reshape(-1, 2, 160, 160, 3)
        encoded = [encoder.eval()(pixels(x)) for x in pairs.split(24)]
        z = torch.nn.functional.layer_norm(torch.cat(encoded), (768,)).half().float()
        targets = torch.cat((z.reshape(len(rows), 400, 768), y.flatten(1, 2)), 1)
        return (array(frames), (kv, mask), normalize(states, "state"),
                (targets, valid), normalize(actions, "action"))
