"""LIBERO startup, state restoration and RGB preprocessing."""

import json
import os
import sys
from collections import deque

import numpy as np
import torch
from PIL import Image


class Simulator:
    def __init__(self, assets, cache, suite_name="libero_spatial"):
        repo = (assets / "libero-sim").resolve()
        self.root = repo / "libero/libero"
        if not (self.root / "bddl_files").is_dir():
            raise FileNotFoundError(f"Expected the LIBERO checkout at {repo}")
        cfg = (cache / "libero-config").resolve()
        cfg.mkdir(parents=True, exist_ok=True)
        config = {
            "benchmark_root": str(self.root),
            "bddl_files": str(self.root / "bddl_files"),
            "init_states": str(self.root / "init_files"),
            "datasets": str((assets / "dataset").resolve()),
            "assets": str(self.root / "assets"),
        }
        (cfg / "config.yaml").write_text(json.dumps(config))
        os.environ["LIBERO_CONFIG_PATH"] = str(cfg)
        os.environ.setdefault("NUMBA_CACHE_DIR", str((cache / "numba").resolve()))
        os.environ.setdefault("MPLCONFIGDIR", str((cache / "mpl").resolve()))
        sys.path.insert(0, str(repo))
        from libero.libero.benchmark import get_benchmark
        from libero.libero.envs import OffScreenRenderEnv

        suite = get_benchmark(suite_name)()
        self.tasks = {task.language: task for task in suite.tasks}
        self.make_env = OffScreenRenderEnv

    def scene(self, name, wrist=False):
        task = self.tasks[name]
        inputs = self.root / "init_files" / task.problem_folder / task.init_states_file
        with torch.serialization.safe_globals(
            [
                np.core.multiarray._reconstruct,
                np.ndarray,
                np.dtype,
                type(np.dtype("float64")),
            ]
        ):
            states = torch.load(inputs, weights_only=True, map_location="cpu")
        env = self.make_env(
            bddl_file_name=str(
                self.root / "bddl_files" / task.problem_folder / task.bddl_file
            ),
            camera_names=["agentview", "robot0_eye_in_hand"] if wrist else ["agentview"],
            camera_heights=256,
            camera_widths=256,
            hard_reset=False,
            control_freq=20,
        )
        return env, states


def rgb_frame(obs, camera="agentview"):
    image = Image.fromarray(obs[camera + "_image"][::-1, ::-1])
    return np.asarray(image.resize((160, 160), Image.Resampling.BILINEAR))


def start(env, state, seed, observe=None):
    from robosuite.utils.errors import RandomizationError

    env.seed(seed)
    for attempt in range(10):
        try:
            env.env.reset()
            break
        except RandomizationError:
            if attempt == 9:
                raise
    if state is not None:
        env.set_init_state(state)
    history = deque(maxlen=4)
    for _ in range(10):
        obs, _, _, _ = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
        history.append(rgb_frame(obs))
        if observe is not None:
            observe(obs)
    if env.check_success():
        raise ValueError("Selected start state already satisfies the goal")
    return history
