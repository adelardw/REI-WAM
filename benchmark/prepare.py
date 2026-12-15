"""Convert the verified OpenVLA libero_spatial_no_noops/1.0.0 shards."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from tfrecord.reader import tfrecord_loader


def main(source, out):
    prompts = json.loads(Path(__file__).with_name("prompts.json").read_text())
    names = [p["original"] for p in prompts]
    files = sorted(source.glob("libero_spatial-train.tfrecord-*"))
    assert len(files) == 16
    out.mkdir(exist_ok=True, parents=True)
    records = []
    with (out / "rgb.bin").open("wb") as stream:
        for path in files:
            for r in tfrecord_loader(str(path), None):
                texts = set(r["steps/language_instruction"])
                assert len(texts) == 1
                task = names.index(texts.pop().decode())
                state = r["steps/observation/state"].reshape(-1, 8)
                action = r["steps/action"].reshape(-1, 7).copy()
                images = r["steps/observation/image"]
                assert len(state) == len(action) == len(images) > 8
                assert np.isin(action[:, 6], [-1.0, 1.0]).all()
                # Raw simulator -1 means open. Our policy uses 1 for open.
                action[:, 6] = (1 - action[:, 6]) / 2
                for buf in images:
                    frame = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
                    # OpenVLA RLDS images are already upright.
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    stream.write(
                        cv2.resize(
                            frame, (160, 160), interpolation=cv2.INTER_AREA
                        ).tobytes()
                    )
                records.append((state, action, task, len(images)))
            print(path.name, len(records), flush=True)
    states, actions, tasks, lengths = zip(*records)
    assert len(tasks) == 432 and set(tasks) == set(range(10))
    assert (
        np.isfinite(np.concatenate(states)).all()
        and np.isfinite(np.concatenate(actions)).all()
    )
    np.savez(
        out / "spatial.npz",
        states=np.concatenate(states),
        actions=np.concatenate(actions),
        tasks=tasks,
        lengths=lengths,
    )
    print("episodes per task", np.bincount(tasks), "frames", sum(lengths))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.source, args.out)
