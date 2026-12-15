"""Lightweight data, split, language and simulator checks before a full run."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch

from benchmark.rollout import Simulator

from .batches import Windows
from .data import SUITES, memory
from .evaluate import episode, trials
from .prepare import fetch, prompts
from .protocol import PROTOCOLS
from .train import load


def main(args):
    fetch(args.root, False)
    torch.set_num_threads(2)
    d = Windows(args.root, args.prepared, SUITES, "cpu")
    assert len(d.rows) == 259917
    goal = d.train[2]
    assert not np.isin(goal.centers, [10053, 10054, 10055, 10056]).any()
    assert len(set(d.val.start[d.ids])) == 128
    train = {name for dataset in d.train for name in dataset.names}
    val = {d.val.names[i] for i in d.val.task[d.ids]}
    assert train.isdisjoint(val)
    texts = prompts(args.root)
    kv, valid = memory(args.prepared / "text", texts, "cpu")
    assert len(texts) == 120 and valid.any(1).all()
    print(
        "Training",
        len(train),
        len(d.rows),
        "validation",
        len(val),
        len(d.ids),
        flush=True,
    )
    if not args.sim:
        return
    args.device = "cpu"
    _, m = load(args)
    m.eval()
    stats = {k: np.asarray(v, dtype=np.float32) for k, v in d.stats.items()}
    for suite, dataset in zip(SUITES, d.train):
        sim = Simulator(args.assets, args.prepared / "sim-check", suite)
        order = list(sim.tasks)
        assert set(order) == set(dataset.names)
        trial = next(trials(suite, order, "openpi"))
        seed = trial["seed"]
        np.random.seed(seed)
        random.seed(seed)
        env, states = sim.scene(trial["canonical"], wrist=True)
        try:
            assert len(states) == 50
            i = texts.index(trial["prompt"])
            with torch.inference_mode():
                fp, n, _ = episode(
                    env,
                    states[0],
                    seed,
                    m,
                    (kv[i : i + 1], valid[i : i + 1]),
                    stats,
                    PROTOCOLS["openpi"],
                    5,
                )
            print(suite, fp, n, "steps (smoke only)", flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("assets", "root", "prepared"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--sim", action="store_true")
    main(parser.parse_args())
