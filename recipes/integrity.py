"""Identify inputs and protect partial and completed evaluations on resume."""

import hashlib
import json
from pathlib import Path

from .data import HELD, SUITES, VIEWS, cache_key, digest, storage
from .prepare import fetch, prompts

PARENT_SHA = "dba07fd855221ed0f2acfe8a0a7cca216b90cbc3defcfacca24ad6bcdce360b4"
VIDEO_SHA = "e89509a1d64dbd117b17d5c32a1d0b1892d3698d75249e4a001cb490ca7e4017"


def write_json(path, value):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def input_hash(root, prepared, assets, multiscale=False):
    fetch(root, False)
    if digest(assets / "vision/model.safetensors") != VIDEO_SHA:
        raise ValueError("Unexpected V-JEPA weights")
    h = hashlib.sha256(VIDEO_SHA.encode())
    files = [storage(prepared, s, v) for s in (*SUITES, HELD) for v in VIEWS]
    if multiscale:
        path = assets / "internvl3-1b"
        files.extend(
            path / name
            for name in (
                "config.json",
                "model.safetensors",
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
                "added_tokens.json",
                "special_tokens_map.json",
                "preprocessor_config.json",
            )
        )
    else:
        files.extend(prepared / "text" / cache_key(s) for s in prompts(root))
    for f in files:
        h.update(f.name.encode())
        h.update(digest(f).encode())
    return h.hexdigest()


def read_trials(path):
    if not path.exists():
        return []
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        # A newline commits a trial. Keep the interrupted suffix for diagnosis.
        boundary = raw.rfind(b"\n") + 1
        path.with_suffix(".partial").write_bytes(raw[boundary:])
        with path.open("r+b") as f:
            f.truncate(boundary)
        raw = raw[:boundary]
    return [json.loads(line) for line in raw.splitlines()]


def check_weights(out, step):
    report = json.loads((out / f"validation-{step}.json").read_text())
    sha = digest(out / f"model-{step}.pt")
    if (
        report.get("event") != "validation"
        or report.get("step") != step
        or report.get("sha256") != sha
        or report.get("config") != digest(out / "config.json")
    ):
        raise ValueError("Validation report, configuration and weights disagree")
    return sha


def bind_run(out, recipe):
    out.mkdir(parents=True, exist_ok=True)
    file = out / "recipe.json"
    if file.exists():
        if json.loads(file.read_text()) != recipe:
            raise ValueError(
                "Use a fresh output directory for different inputs or settings"
            )
    elif (
        any(out.glob("*.pt")) or any(out.glob("*.json*")) or (out / "complete").exists()
    ):
        raise ValueError("Unidentified prior run")
    else:
        write_json(file, recipe)


def guard():
    import os
    from dataclasses import asdict

    from .protocol import BUDGETS, PROTOCOLS

    env = os.environ
    out = Path(env["OUT"])
    budget = BUDGETS[env["BUDGET"]]
    spec = PROTOCOLS[env["PROTOCOL"]]
    fingerprint = input_hash(
        Path(env["ROOT"]),
        Path(env["PREPARED"]),
        Path(env["ASSETS"]),
        bool(budget.transfer_step),
    )
    info = {
        "budget": env["BUDGET"],
        "schedule": asdict(budget),
        "micro": int(env["MICRO"]),
        "suite": env.get("SUITE") if env["BUDGET"] == "oft" else None,
        "evaluation": env["PROTOCOL"],
        "settings": asdict(spec),
        "development": asdict(PROTOCOLS["dev"]),
        "device": env["DEVICE"],
        "inputs": fingerprint,
    }
    if budget.transfer_step:
        if digest(Path(env["PARENT"])) != PARENT_SHA:
            raise ValueError("Parent weights do not match the published 50k checkpoint")
        info.update(parent=PARENT_SHA, image_rows=3)
    bind_run(out, json.loads(json.dumps(info)))
    if (out / "config.json").exists():
        config = json.loads((out / "config.json").read_text())
        if config["budget"] != info["budget"] or config["recipe"] != digest(
            out / "recipe.json"
        ):
            raise ValueError("Incompatible training configuration")
    for p in out.glob("validation-*.json"):
        step = int(p.stem.split("-")[1])
        check_weights(out, step)
    print(budget.steps)


if __name__ == "__main__":
    guard()
