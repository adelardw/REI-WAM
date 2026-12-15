"""Write the exact unpadded Qwen memories expected by train_spatial."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rei_wam import ReiWAM
from rei_wam.backbones import load_text


def main(args):
    torch.set_num_threads(4)
    qwen, tokenizer = load_text(args.qwen)
    suites = json.loads((ROOT / "results/predictor/split.json").read_text())["suites"]
    args.cache.mkdir(exist_ok=True, parents=True)
    names = [v for suite in suites.values() for v in suite["task_names"].values()]
    for text in names:
        key = hashlib.sha256(text.encode() + b"\0").hexdigest()
        kv, mask = ReiWAM.prefix(qwen, tokenizer, [text])
        assert mask.all() and kv.isfinite().all()
        np.save(args.cache / (key + ".npy"), kv[0].numpy())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--qwen", required=True, type=Path)
    p.add_argument("--cache", required=True, type=Path)
    main(p.parse_args())
