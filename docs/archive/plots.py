"""Rebuild the README plots from the included measurements."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

plt.switch_backend("Agg")
ROOT = Path(__file__).parent
INK, BLUE, GREEN, ORANGE = "#192b48", "#1868bd", "#09765f", "#bf570d"
plt.rcParams.update(
    {
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.titleweight": "bold",
        "xtick.color": INK,
        "ytick.color": INK,
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)


def save(fig, name):
    fig.savefig(ROOT / name, dpi=165, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def training():
    log = np.genfromtxt(ROOT / "training.csv", delimiter=",", names=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.1), layout="constrained")
    for ax, key, title, color in zip(
        axes,
        ["total", "flow_mse", "video_mae"],
        ["Total loss", "Action flow · MSE", "Video forecast · MAE"],
        [INK, GREEN, ORANGE],
    ):
        y = log[key]
        average = np.convolve(y, np.ones(10) / 10, mode="valid")
        ax.plot(log["step"], y, color=color, alpha=0.23, lw=1)
        ax.plot(log["step"][9:], average, color=color, lw=2)
        ax.set_title(title, loc="left", pad=10)
        ax.grid(axis="y", alpha=0.2)
        ax.set_xticks([0, 5000, 10000, 15000], ["0", "5k", "10k", "15k"])
        ax.set_xlabel("Training step")
    save(fig, "training.png")


def rollouts():
    with (ROOT / "rollouts.csv").open() as f:
        rows = list(csv.DictReader(f))
    names = {
        0: "Next to cookie box",
        1: "In top drawer",
        2: "On ramekin",
        4: "Between plate and ramekin",
        5: "On cookie box",
        6: "Next to plate",
        7: "Next to ramekin",
        9: "On cabinet",
        3: "On stove",
        8: "Center of table",
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True, layout="constrained")
    for ax, step in zip(axes, ["9833", "18489"]):
        for i, task in enumerate(names):
            trials = [r for r in rows if r["step"] == step and int(r["task"]) == task]
            assert len(trials) == 5
            for r in trials:
                lift = float(r["max_bowl_lift_cm"])
                success = r["success"] == "True"
                color = GREEN if success else "#ffdbab" if lift >= 5 else "#e8edf5"
                x = int(r["initial_state"])
                ax.add_patch(plt.Rectangle((x - 0.47, i - 0.43), 0.94, 0.86, color=color))
                ax.text(
                    x, i, f"{lift:.1f}", va="center", ha="center", color="white" if success else INK
                )
            count = sum(r["success"] == "True" for r in trials)
            ax.text(5, i, f"{count}/5", va="center", ha="center", weight="bold")
        ax.axhline(7.5, color=INK, linewidth=1)
        ax.set_yticks(range(10), [f"{k}   {v}" for k, v in names.items()])
        ax.set_xticks(range(6), [f"S{j}" for j in range(5)] + ["Success"])
        ax.xaxis.tick_top()
        ax.set(xlim=(-0.5, 5.6), ylim=(9.5, -0.5))
        ax.set_title(f"Step {int(step):,}", pad=12)
    fig.suptitle(
        "Maximum bowl lift (cm) by start · held-out tasks below the line",
        fontweight="bold",
        fontsize=14,
    )
    save(fig, "rollouts.png")


def attention():
    weights = np.array(json.loads((ROOT / "attention.json").read_text()))
    assert weights.shape == (5, 2, 13, 8, 5)
    np.testing.assert_allclose(weights.sum(-1), 1, atol=4e-6)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    cmap = LinearSegmentedColormap.from_list("blue", ["#edf5ff", BLUE, "#103560"])
    for b, ax in enumerate(axes):
        data = weights[:, b, 0].mean(0)
        ax.imshow(data, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(5), ["Text", "+1–2", "+3–4", "+5–6", "+7–8"])
        ax.set_yticks(range(8), [f"a{i}" for i in range(8)])
        ax.xaxis.tick_top()
        ax.set_title(["Block 1 · paired map", "Block 2 · all maps"][b], pad=14)
        for (i, j), val in np.ndenumerate(data):
            masked = b == 0 and j > 0 and j != i // 2 + 1
            label = "—" if masked else f"{100 * val:.1f}%"
            ax.text(j, i, label, ha="center", va="center", color=INK if val < 0.3 else "white")
    save(fig, "attention.png")


def instructions():
    scheduled = json.loads((ROOT / "validation.json").read_text())
    local = json.loads((ROOT / "validation-macos.json").read_text())
    rows = [r for r in local if r["event"] == "text_probe"]
    rows += [r for r in scheduled if r["event"] == "text_probe" and r["cohort"].startswith("goal_")]
    labels = {
        "spatial_unseen_tasks": "Spatial · held out",
        "goal_destination_start": "Goal · destination at start",
        "goal_destination_closed": "Goal · destination, gripper closed",
        "goal_object_start": "Goal · object at start",
    }
    fig, ax = plt.subplots(figsize=(9, 3.2))
    for i, row in enumerate(rows):
        n = row["windows"]
        p = row["xyz_win_rate"]
        ax.barh(i, p, color=BLUE if i >= 2 else ORANGE, height=0.56)
        ax.text(p + 0.02, i, f"{round(n * p)}/{n}", va="center")
    ax.set_yticks(range(len(rows)), [f"{labels[r['cohort']]}   /   {r['step']:,}" for r in rows])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set(xlim=(0, 1.14), ylim=(len(rows) - 0.4, -0.6))
    ax.set_title("Lower XYZ error with the correct instruction", loc="left", pad=12)
    save(fig, "instructions.png")


if __name__ == "__main__":
    training()
    rollouts()
    attention()
    instructions()
