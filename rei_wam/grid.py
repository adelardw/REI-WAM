"""Token order: main history, wrist history, near future, distant future."""

import torch

FAR = (16, 32, 64)
OBS = 2 * 2 * 100
NEAR = 4 * 100
TOTAL = OBS + NEAR + len(FAR) * 25


def coordinates():
    # Both views share time coordinates. Each distant token covers a 2x2 cell.
    def grid(times, centers):
        axes = torch.meshgrid(torch.tensor(times), centers, centers, indexing="ij")
        return torch.stack(axes, -1).reshape(-1, 3)

    fine = torch.arange(10).float()
    history = grid([0., 1.], fine)
    near = grid([2., 3., 4., 5.], fine)
    far = grid([1 + h / 2 for h in FAR], torch.arange(5) * 2 + 0.5)
    return torch.cat((history, history, near, far)).unbind(-1)
