"""Find visually similar training starts with different instructions and motions."""

import numpy as np
from scipy.spatial.transform import Rotation


def matching_starts(d, views, std):
    starts = np.intersect1d(np.unique(d.start), d.centers)
    n = len(starts)
    # Both RGB streams. Block means avoid comparing isolated compression artifacts.
    thumb = np.stack(
        [view[starts].reshape(n, 16, 10, 16, 10, 3).mean((2, 4)) for view in views], 1
    ).reshape(n, -1)
    norm = np.sum(thumb**2, axis=1)
    distance = np.sqrt(
        np.maximum(0, norm[:, None] + norm - 2 * (thumb @ thumb.T)) / thumb.shape[1]
    )
    distance[d.task[starts, None] == d.task[starts]] = np.inf
    neighbors = np.argsort(distance, axis=1, kind="stable")[:, :5]
    mutual = np.zeros((n, n), dtype=bool)
    mutual[np.arange(n)[:, None], neighbors] = True
    i, j = np.where(np.triu(mutual & mutual.T & (distance <= 16), 1))

    xyz = d.state[starts, :3]
    R = Rotation.from_rotvec(d.state[starts, 3:6])
    closed = np.flatnonzero(d.action[:, 6] == 0)
    if not len(closed):
        return np.empty((0, 2), dtype=np.int64)
    first = closed[np.minimum(np.searchsorted(closed, starts), len(closed) - 1)]
    valid = (d.start[first] == starts) & (first > starts)
    turn = R.inv() * Rotation.from_rotvec(d.state[first, 3:6])
    first5 = d.action[starts[:, None] + np.arange(5), :6] / np.asarray(std)[:6]
    delta = first5[i] - first5[j]
    good = (
        valid[i]
        & valid[j]
        & (np.linalg.norm(xyz[i] - xyz[j], axis=1) <= 0.02)
        & ((R[i].inv() * R[j]).magnitude() <= np.deg2rad(2))
        & ((turn[i].inv() * turn[j]).magnitude() >= np.deg2rad(20))
        & (np.mean(delta**2, axis=(1, 2)) >= 0.5**2)
        & (np.mean(delta[:, :, 3:] ** 2, axis=(1, 2)) >= 0.25**2)
    )
    return np.searchsorted(d.centers, starts[np.stack([i[good], j[good]], 1)])


def pair_pool(data):
    pairs, offset = [], 0
    for d, views in zip(data.train, data.frames):
        pairs.append(matching_starts(d, views, data.stats["action_std"]) + offset)
        offset += len(d.centers)
    if not any(map(len, pairs)):
        raise ValueError("No compatible training pairs")
    print(
        "Matched starts",
        {d.name: len(x) for d, x in zip(data.train, pairs)},
        flush=True,
    )
    return np.concatenate(pairs)
