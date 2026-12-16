"""Rebuild both README figures from the published CSVs with matplotlib and NumPy."""

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).parent
INK, MUTED, GRID = "#132E44", "#486277", "#DDE6EB"
TEAL, AMBER, BLUE = "#00796C", "#BC5017", "#295AAB"
NAMES = {"libero_spatial": "Spatial", "libero_object": "Object",
         "libero_goal": "Goal", "libero_10": "Long"}
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.spines.bottom": False,
    "xtick.major.size": 0, "ytick.major.size": 0, "axes.axisbelow": True,
})


def read(name):
    with (HERE / name).open() as f:
        return list(csv.DictReader(f))


def series(rows, name):
    return np.array([float(r[name]) for r in rows])


def heading(fig, title, caption):
    fig.text(.055, .925, title, fontsize=19, weight="bold", va="center")
    fig.text(.055, .862, caption, fontsize=12, color=MUTED, va="center")


def benchmark():
    tasks = read("tasks.csv")
    grouped = [series([r for r in tasks if r["suite"] == s], "success_pct") for s in NAMES]
    scores = [np.mean(g) for g in grouped]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.8, 5.2), width_ratios=(1.15, 1))
    fig.subplots_adjust(left=.151, right=.928, wspace=.23, top=.69, bottom=.19)
    heading(fig, f"REI-WAM   /   {np.mean(scores):.1f}% on LIBERO",
            "50k updates    •    40 training tasks    •    50 benchmark starts per task    •    2,000 rollouts")
    for ax, title in zip((a, b), ("Suite success rate", "Individual task success rates")):
        ax.set_title(title, fontsize=13, weight="bold", pad=15, loc="left")
        ax.set(xlim=(0, 100), ylim=(3.5, -.5), xticks=np.arange(0, 101, 20))
        ax.xaxis.set_major_formatter(PercentFormatter(100, 0))
        ax.tick_params(pad=9)
        ax.grid(axis="x", color=GRID)
        ax.axvline(80, ls=(0, (3, 3)), lw=1.2, color=MUTED)
    a.set_yticks(range(4), list(NAMES.values()), fontsize=12)
    b.set_yticks([])
    for y, (group, mean) in enumerate(zip(grouped, scores)):
        a.barh(y, mean, height=.54, color=TEAL)
        a.text(mean-2, y, f"{mean:.1f}%", ha="right", va="center", color="white", weight="bold")
        # Offset close scores vertically to keep all ten observations visible.
        stacks = []
        for v in sorted(group):
            lane = next(i for i in [0, 1, -1, 2, -2, 3, -3, 4, -4]
                        if all(abs(prev-v) >= 3.5 or j != i for prev, j in stacks))
            stacks.append((v, lane))
        for value, lane in stacks:
            b.scatter(value, y + lane*.144, s=48, c=BLUE, edgecolors="white", lw=.65,
                      zorder=3, clip_on=False)
    fig.text(.055, .055, "Each dot represents one task. The dashed line marks 80% for reference.",
             color=MUTED, fontsize=10.5)
    fig.savefig(HERE / "benchmark.png", dpi=160)
    plt.close(fig)


def learning():
    checks = read("checkpoints.csv")
    train = read("training.csv")
    x = series(checks, "step") / 1000
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.3))
    fig.subplots_adjust(left=.108, right=.935, top=.73, bottom=.13, wspace=.27, hspace=.66)
    heading(fig, "REI-WAM   /   Training and evaluation at 10k intervals",
            "Development success rose from 25 to 26 of 40 in the last interval. Cross-suite flow error increased after 20k.")
    a, b, c, d = axes.flat
    titles = ["Development success   /   40 fixed starts", "Action flow MSE   /   lower is better",
              "LIBERO-90 loss   /   128 fixed windows", "Learning rate   /   fraction of peak"]
    for ax, title in zip(axes.flat, titles):
        ax.set_title(title, fontsize=12.3, weight="bold", loc="left", pad=17)
        ax.grid(axis="y", color=GRID)
        ax.tick_params(pad=7)
        ax.set_xlim(0, 51)
        ax.set_xticks(np.arange(0, 51, 10), ["0", "10k", "20k", "30k", "40k", "50k"])
    counts = series(checks, "dev_success")
    a.set_ylim(0, 100)
    a.yaxis.set_major_formatter(PercentFormatter(100, 0))
    a.plot(x, counts * 2.5, "o-", color=TEAL, lw=2.5)
    for step, n in zip(x, counts):
        a.annotate(f"{n:.0f}/40", (step, n*2.5), xytext=(0, 11), color=TEAL,
                   fontsize=10.5, textcoords="offset points", ha="center", weight="bold")
    b.set_ylim(.20, .55)
    b.plot(x, series(checks, "train_flow_mean"), "o-", color=BLUE, lw=2.4, label="Train¹")
    b.plot(x, series(checks, "val_flow"), "s-", color=AMBER, lw=2.4, label="LIBERO-90")
    b.legend(loc="lower left", bbox_to_anchor=(0, .03), frameon=False, handlelength=1.2,
             ncol=2, fontsize=10, borderaxespad=.1, columnspacing=.9)
    loss = series(checks, "val_loss")
    c.plot(x, loss, "s-", color=AMBER, lw=2.5)
    c.set_ylim(3.18, 3.405)
    for step, value in zip(x, loss):
        c.annotate(f"{value:.3f}", (step, value), xytext=(12 if step == 20 else 0, 11), color=AMBER,
                   fontsize=10.5, textcoords="offset points", ha="center", weight="bold")
    rate = series(train, "head_lr")
    d.plot(series(train, "step")/1000, rate/rate.max()*100, lw=2.5, color=BLUE)
    d.set_ylim(0, 110)
    d.yaxis.set_major_formatter(PercentFormatter(100, 0))
    d.annotate("10% at 50k", (50, 10), xytext=(-5, 15), ha="right", color=BLUE,
               textcoords="offset points", fontsize=10.5, weight="bold")
    fig.text(.055, .045, "¹ Mean of 40 training logs from the preceding 2k updates. "
             "LIBERO-90 uses different tasks and fixed flow times.", fontsize=10.5, color=MUTED)
    fig.savefig(HERE / "learning.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    benchmark()
    learning()
