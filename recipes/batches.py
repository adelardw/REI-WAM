"""One chunk of eight actions per context. Future labels use the main view."""

import numpy as np
import torch

from rei_wam import future_targets
from rei_wam.forecast import FAR
from rei_wam.model import pixels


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
        z = torch.nn.functional.layer_norm(encoder.eval()(pixels(rgb)), (768,)).float()
        y[valid] = z.reshape(-1, 5, 2, 5, 2, 768).mean((2, 4)).flatten(1, 2)
    return y


from .data import (
    HELD,
    VIEWS,
    Episodes,
    memory,
    normalization,
    storage,
    validation_centers,
)


def open_rgb(prepared, name, n):
    maps = []
    for view in VIEWS:
        path = storage(prepared, name, view)
        if path.stat().st_size != n * 160 * 160 * 3:
            raise ValueError(f"Truncated RGB cache {path}")
        maps.append(np.memmap(path, dtype=np.uint8, mode="r", shape=(n, 160, 160, 3)))
    return maps


class Windows:
    def __init__(self, root, prepared, suites, device, reader=None):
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
        self.reader = reader
        if reader is None:
            self.text = memory(prepared / "text", labels, device)
        else:
            from .matching import pair_pool

            self.text = reader.prefill(labels)
            self.pairs = pair_pool(self)
        self.index = {s: i for i, s in enumerate(labels)}
        if len(labels) != len(self.index):
            raise ValueError("Duplicated task across splits")

    def validation_far(self, run):
        """Keep validation labels in their own file, separate from policy inputs."""
        from .prepare import decode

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

    def plan(self, rows, noise, tau, step):
        # Decide on the global batch before slicing it into microbatches.
        rng = np.random.default_rng([1912, step, 81])
        pool = len(rows)
        if step % 4 == 0:
            pool -= 2
            rows[-2:] = self.pairs[rng.integers(len(self.pairs))]
            noise[-1].copy_(noise[-2])
            tau[-1].copy_(tau[-2])
        selected = rng.choice(pool, 3, replace=False)
        images, texts = [], []
        for i, center in self.rows[rows[selected]]:
            images.append(self.frames[i][0][center])
            d = self.train[i]
            texts.append(d.names[d.task[center]])
        kv, mask = self.reader.prefill(texts, torch.as_tensor(np.stack(images)))
        return {int(j): (k, m) for j, k, m in zip(selected, kv, mask)}

    def get(self, rows, model_encoder, validation=False, pictures=None, offset=0):
        frames, states, actions, labels, targets = [], [], [], [], []
        distant, masks = [], []
        for row in rows:
            if validation:
                d = self.val
                center = self.ids[row]
                main, wrist = (
                    x.reshape(-1, 12, 160, 160, 3)[row] for x in self.val_rgb
                )
            else:
                i, center = self.rows[row]
                d = self.train[i]
            hist, future = d.indices(np.array([center]))
            if not validation:
                a, b = self.frames[i]
                main = a[np.concatenate((hist[0], future[0]))]
                wrist = b[hist[0]]
                if self.reader is not None:
                    indices, valid = far_indices(d.start, center)
                    distant.append(a[indices])
                    masks.append(valid)
            frames.append(np.stack([main[:4], wrist[:4]]))
            targets.append(main[4:])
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
        if pictures:
            for j in range(len(rows)):
                if j + offset in pictures:
                    k, m = pictures[j + offset]
                    kv[j].zero_()[..., : len(m), :] = k
                    mask[j].zero_()[: len(m)] = m
        y = future_targets(model_encoder, array(targets))
        if masks:
            valid = array(masks)
            rgb = torch.as_tensor(np.concatenate(distant), device=self.device)
            y = (y, far_targets(model_encoder, rgb, valid), valid)
        return {
            "frames": array(frames),
            "prefix": (kv, mask),
            "states": normalize(states, "state"),
            "actions": normalize(actions, "action"),
            "targets": y,
        }
