#!/usr/bin/env bash
# Run from the repository root with assets, prepared data and prefix cache available.
set -euo pipefail
: "${ASSETS:?}" "${CACHE:?}" "${GOAL_RGB:?}"
out=${OUT:-spatial-results}
mkdir -p "$out"
export PYTHONUNBUFFERED=1
common=(--assets "$ASSETS" --cache "$CACHE")
for step in 10000 20000 30000 40000 50000; do
    if [[ -f "$out/$step.done" ]]; then continue; fi
    echo "$(date -u) training through $step"
    python benchmark/train_spatial.py "${common[@]}" --prepared prepared --run "$out" --until "$step"
    checkpoint=(--weights "$out/model-$step.pt" --config "$out/config.json")
    python benchmark/goal_loss.py "${common[@]}" "${checkpoint[@]}" --rgb "$GOAL_RGB" --output "$out/goal-$step.json"
    python benchmark/evaluate.py "${common[@]}" "${checkpoint[@]}" --device cuda --development \
        --seed 18041937 --output "$out/dev-$step.jsonl"
    touch "$out/$step.done"
done
for seed in 7 11 19; do
    echo "$(date -u) official Spatial evaluation seed $seed"
    python benchmark/evaluate.py "${common[@]}" --device cuda --official --seed "$seed" \
        --weights "$out/model-50000.pt" --config "$out/config.json" --output "$out/official-$seed.jsonl"
done
python benchmark/report.py "$out"
touch "$out/complete"
