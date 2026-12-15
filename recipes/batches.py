"""One chunk of eight actions per context. Future labels use the main view."""

import numpy as np
import torch

from rei_wam import future_targets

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
    def __init__(self, root, prepared, suites, device):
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
        self.text = memory(prepared / "text", labels, device)
        self.index = {s: i for i, s in enumerate(labels)}
        if len(labels) != len(self.index):
            raise ValueError("Duplicated task across splits")

    def get(self, rows, model_encoder, validation=False):
        frames, states, actions, labels, targets = [], [], [], [], []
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

        return {
            "frames": array(frames),
            "prefix": tuple(t[labels] for t in self.text),
            "states": normalize(states, "state"),
            "actions": normalize(actions, "action"),
            "targets": future_targets(model_encoder, array(targets)),
        }
