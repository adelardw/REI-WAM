"""Audit the published LIBERO tables without model weights or a simulator."""

import csv
import json
from collections import Counter
from math import isclose
from pathlib import Path
from statistics import mean

HERE = Path(__file__).parent


def read(name):
    with (HERE / name).open() as f:
        return list(csv.DictReader(f))


def success(r, key="success"):
    assert r[key] in ("True", "False")
    return r[key] == "True"


def main():
    run = json.loads((HERE / "run.json").read_text())
    spec = run["evaluation"]
    suites = run["suites"]
    limits = dict(zip(suites, spec["limits"]))
    tasks = {(s, str(i)) for s in suites for i in range(10)}
    summary = read("tasks.csv")
    assert len(summary) == len(tasks)
    names = {(r["suite"], r["task"]): r["prompt"] for r in summary}
    assert set(names) == tasks
    primary = read("rollouts.csv")
    dev = read("development.csv")
    checks = read("checkpoints.csv")
    steps = list(range(10000, 50001, 10000))
    assert [int(r["step"]) for r in checks] == steps
    assert len(primary) == len(tasks) * spec["trials"] == 2000
    assert len(dev) == len(tasks) * len(steps) == 200
    seen = set()
    wins = Counter()
    for r in primary + dev:
        key = r["suite"], r["task"]
        assert names[key] == r["canonical"]
        assert int(r["limit"]) == limits[key[0]]
        assert 1 <= int(r["steps"]) <= int(r["limit"])
        assert all(int(r[k]) == spec[k] for k in ("execute", "euler"))
        assert len(r["initial"]) == 64
        success(r)
    for r in primary:
        key = r["suite"], r["task"]
        index = int(r["index"])
        assert 0 <= index < spec["trials"] and int(r["step"]) == run["steps"]
        assert (key, index) not in seen
        seen.add((key, index))
        wins[key] += success(r)
    for r in summary:
        count = wins[r["suite"], r["task"]]
        assert int(r["success"]) == count and int(r["n"]) == spec["trials"]
        assert int(r["errors"]) == int(r["n"]) - count
        assert isclose(float(r["success_pct"]), 100 * count / int(r["n"]))
    for s in suites:
        count = sum(wins[k] for k in tasks if k[0] == s)
        score = run["scores"][s + "/original"]
        assert count == score["successes"] and score["trials"] == 500
        assert isclose(count / 500, score["rate"])
        print(s, count, "/ 500")
    assert isclose(sum(wins.values()) / len(primary), run["scores"]["four_suite_mean"])
    assert not {r["initial"] for r in primary} & {r["initial"] for r in dev}
    starts, outcomes = {}, {}
    train = read("training.csv")
    for c in checks:
        step = int(c["step"])
        by_task = {}
        for r in dev:
            if int(r["step"]) != step:
                continue
            k = r["suite"], r["task"]
            fp = r["initial"], r["seed"]
            assert starts.setdefault(k, fp) == fp
            by_task[k] = success(r)
        assert set(by_task) == tasks
        assert sum(by_task.values()) == int(c["dev_success"])
        for s in suites:
            assert sum(by_task[k] for k in tasks if k[0] == s) == int(c[s])
        outcomes[step] = {k for k in tasks if by_task[k]}
        logged = [float(r["flow"]) for r in train if step - 2000 < int(r["step"]) <= step
                  and int(r["step"]) % 50 == 0]
        assert len(logged) == 40 and isclose(mean(logged), float(c["train_flow_mean"]))
        maps = float(c["val_map_mae"]) + float(c["val_motion_mse"])
        visual = (12 * maps + float(c["val_clean_visual"])) / 13
        assert isclose(float(c["val_loss"]), float(c["val_flow"]) + float(c["weight"]) * visual)
    last, prev = outcomes[50000], outcomes[40000]
    print("Final benchmark", sum(wins.values()), "/", len(primary))
    print("40k to 50k development wins/losses", len(last - prev), len(prev - last))
    extra = read("paired.csv")
    assert len(extra) == 40 and {(r["suite"], r["task"]) for r in extra} == tasks
    assert not {r["initial"] for r in primary + dev} & {r["initial"] for r in extra}
    for mode in ("baseline", "eight", "once"):
        print("Additional resets", mode, sum(success(r, mode) for r in extra), "/ 40")


if __name__ == "__main__":
    main()
