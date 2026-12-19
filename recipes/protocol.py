"""Adapted training budgets and named LIBERO evaluation protocols."""

from dataclasses import dataclass, replace
from math import cos, pi

from .data import SUITES


@dataclass(frozen=True)
class Budget:
    steps: int
    batch: int
    warmup: int
    lora_lr: float
    head_lr: float
    floor: float = 0.1
    time: str = "uniform"
    beta2: float = 0.999
    decay: float = 0.01
    clip: float = 1.0
    drop_after: int = 0
    cosine_end: int = 0
    multiscale: bool = False

    def rates(self, step):
        if not 1 <= step <= self.steps:
            raise ValueError("Step outside the declared training schedule")
        if self.drop_after:
            factor = 1.0 if step <= self.drop_after else self.floor
            return self.lora_lr * factor, self.head_lr * factor
        end = self.cosine_end or self.steps
        phase = min(1.0, max(0, step - self.warmup) / (end - self.warmup))
        factor = min(1.0, step / self.warmup) * (
            self.floor + (1 - self.floor) * (1 + cos(pi * phase)) / 2
        )
        return self.lora_lr * factor, self.head_lr * factor


LAJEPA = "multiscale-lajepa"
EXPERT_DROPOUT = "multiscale-dropout"
COMPACT_EXPERT = "multiscale-compact"
COMPACT_LOW_LR = "multiscale-compact-1e-6"
COMPACT_BUDGETS = (COMPACT_EXPERT, COMPACT_LOW_LR)
FULL_WARMUP = "multiscale-full-48"
REGULARIZED = (*COMPACT_BUDGETS, FULL_WARMUP)
COMPACT_WIDTH = 192
ATTENTION_PROBABILITY = 0.05
RESIDUAL_PROBABILITY = 0.02
FFN_PROBABILITY = 0.02
# Reuse the reference run's train-only gradient calibration to isolate augmentation.
# Reference config SHA256 473e10572b01fc2d136bcc1f98777d53b73d9c708842ac960554bebaafe103c1
REFERENCE_WEIGHT = 8.455189241912837


def visual_weight(budget_name, calibrated):
    return REFERENCE_WEIGHT if budget_name == LAJEPA else calibrated


# These port the stated budgets. The model, horizon and joint loss stay REI-WAM.
BUDGETS = {
    "multiscale-scratch": Budget(100000, 24, 600, 1e-4, 2.2e-4, multiscale=True),
    "rei": Budget(50000, 24, 300, 1e-4, 2.2e-4),
    "vjepa-policy": Budget(21360, 128, 1068, 1e-4, 1e-4, time="vjepa"),
    "openpi05": Budget(30000, 256, 10000, 5e-5, 5e-5, 1.0, "beta", 0.95, 1e-10),
    "smolvla": Budget(
        100000, 64, 1000, 1e-4, 1e-4, 0.025, "beta", 0.95, 1e-10, 10.0, cosine_end=25000
    ),
    "fastwam": Budget(10 * (259917 // 128), 128, 300, 1e-4, 1e-4),
    "oft": Budget(150000, 64, 1, 5e-4, 5e-4, drop_after=100000),
}


# Keep the schedule (including time sampling) identical.
BUDGETS[LAJEPA] = BUDGETS["multiscale-scratch"]
BUDGETS[EXPERT_DROPOUT] = BUDGETS["multiscale-scratch"]
BUDGETS[COMPACT_EXPERT] = BUDGETS["multiscale-scratch"]
BUDGETS[COMPACT_LOW_LR] = replace(BUDGETS[COMPACT_EXPERT], lora_lr=1e-6, head_lr=1e-6)


BUDGETS[FULL_WARMUP] = Budget(100000, 48, 20000, 6e-5, 6e-5, multiscale=True)


@dataclass(frozen=True)
class Protocol:
    trials: int
    execute: int
    euler: int = 5
    limits: tuple = (220, 280, 300, 520)
    seed: int = 7
    supplied: bool = True

    def horizon(self, suite):
        return self.limits[SUITES.index(suite)]

    def noise_seed(self, suite, task, index):
        if not (0 <= task < 10 and 0 <= index < self.trials):
            raise ValueError("Invalid trial")
        return self.seed * 10000 + SUITES.index(suite) * 1000 + task * 100 + index


PROTOCOLS = {
    "dev": Protocol(1, 5, seed=1912, supplied=False),
    "openpi": Protocol(50, 5, seed=7),
    "openvla": Protocol(50, 1, seed=7),
    "oft": Protocol(50, 8, seed=7),
    "smolvla": Protocol(10, 1, 10, (280, 280, 300, 520)),
    "openwam": Protocol(50, 5, 5, (600, 600, 600, 700), 42),
    "language": Protocol(16, 5, seed=300437, supplied=False),
}
