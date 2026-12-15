"""Fetch only the pinned shards, verify, then decode each camera once."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch

from .data import (
    HELD,
    MANIFEST,
    REVISION,
    SUITES,
    VIEWS,
    Episodes,
    cache_key,
    digest,
    storage,
    validation_centers,
)


def fetch(root, download):
    for name, expected in MANIFEST.items():
        path = root / name
        if not path.exists() and download:
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/datasets/nvidia/LIBERO_LeRobot_v3/resolve/{REVISION}/{name}"
            tmp = path.with_suffix(path.suffix + ".part")
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "4",
                    "--max-time",
                    "900",
                    "-o",
                    str(tmp),
                    url,
                ],
                check=True,
            )
            if digest(tmp) != expected:
                raise ValueError(f"Bad download {name}")
            tmp.replace(path)
        if digest(path) != expected:
            raise ValueError(f"Wrong revision or damaged file {name}")


def align_goal(path, tmp, dst, count):
    # Only insert an unused slot after verifying the exact gap. Never train
    # on the placeholder, or shift the remaining 41,988 wrist observations.
    pts = subprocess.check_output(
        [
            "ffprobe",
            "-loglevel",
            "error",
            "-select_streams",
            "v",
            "-show_entries",
            "frame=best_effort_timestamp_time",
            "-of",
            "csv=p=0",
            str(path),
        ]
    )
    ids = np.rint(np.fromstring(pts.decode(), sep=" ") * 20).astype(int)
    np.testing.assert_array_equal(ids, np.delete(np.arange(count), 10053))
    stride = 160 * 160 * 3
    if tmp.stat().st_size != (count - 1) * stride:
        raise ValueError("Unexpected Goal gap")
    fixed = dst.with_suffix(".aligned")
    with tmp.open("rb") as src, fixed.open("wb") as out:
        for i in range(10053):
            out.write(src.read(stride))
        out.write(bytes(stride))
        shutil.copyfileobj(src, out)
    fixed.replace(tmp)


def decode(sources, dst, take=None):
    n = sum(count for _, count in sources)
    expected = (len(take) if take is not None else n) * 160 * 160 * 3
    if dst.exists():
        if dst.stat().st_size != expected:
            raise ValueError(f"Wrong cache size for {dst}")
        return
    tmp = dst.with_suffix(".partial")
    with tmp.open("wb") as stream:
        for path, count in sources:
            before = stream.tell()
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
            if take is None:
                subprocess.run(cmd, stdout=stream, check=True)
                if stream.tell() - before != count * 160 * 160 * 3:
                    if dst.name != "libero_goal-wrist_image.rgb":
                        raise ValueError(f"Wrong frame count in {path}")
                    stream.flush()
                    align_goal(path, tmp, dst, count)
            else:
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


def prompts(root):
    labels = [s for name in SUITES for s in Episodes(root / name).names]
    val, ids = validation_centers(root)
    labels += [val.names[i] for i in np.unique(val.task[ids])]
    rewrites = json.loads(Path(__file__).with_name("paraphrases.json").read_text())
    labels += [s for pair in rewrites.values() for s in pair]
    return list(dict.fromkeys(labels))


def prefill(root, cache, qwen):
    from rei_wam import ReiWAM
    from rei_wam.backbones import load_text

    names = prompts(root)
    cache.mkdir(parents=True, exist_ok=True)
    missing = [s for s in names if not (cache / cache_key(s)).is_file()]
    if missing:
        model, tokenizer = load_text(qwen)
        for text in missing:
            kv, mask = ReiWAM.prefix(model, tokenizer, [text])
            assert mask.all() and kv.isfinite().all()
            np.save(cache / cache_key(text), kv[0].numpy())
    print(len(names), "prompts checked,", len(missing), "new", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--qwen", type=Path)
    parser.add_argument("--text-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    fetch(args.root, args.download)
    args.out.mkdir(exist_ok=True, parents=True)
    if args.qwen:
        prefill(args.root, args.out / "text", args.qwen)
    if args.text_only:
        return
    val, ids = validation_centers(args.root)
    take = np.concatenate(val.indices(ids), axis=1).flatten()
    print(
        "Validation",
        len(ids),
        "episodes,",
        len(set(val.task[ids])),
        "tasks",
        flush=True,
    )
    for view in VIEWS:
        decode(val.videos[view], storage(args.out, HELD, view), take)
    for name in SUITES:
        d = Episodes(args.root / name)
        for view in VIEWS:
            decode(d.videos[view], storage(args.out, name, view))
        print(name, len(d.lengths), len(d.centers), flush=True)


if __name__ == "__main__":
    main()
