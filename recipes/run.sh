#!/usr/bin/env bash
# Launch exactly one budget. Separate run directories prevent cross-protocol resume.
set -euo pipefail
: "${ROOT:?dataset root}" "${PREPARED:?decoded RGB and text cache}" "${ASSETS:?backbones and simulator}" "${OUT:?output directory}"
budget=${BUDGET:-rei}
case "$budget" in
    smolvla|oft) default_protocol=$budget ;;
    *) default_protocol=openpi ;;
esac
protocol=${PROTOCOL:-$default_protocol}
device=${DEVICE:-cuda}
mkdir -p "$OUT"
export PYTHONUNBUFFERED=1 BUDGET="$budget" PROTOCOL="$protocol" DEVICE="$device" MICRO="${MICRO:-4}"
common=(--root "$ROOT" --prepared "$PREPARED" --assets "$ASSETS" --run "$OUT" --device "$device")
train=(--budget "$budget" --micro "${MICRO:-4}")
if [[ $budget == oft ]]; then train+=(--suite "${SUITE:?select one LIBERO suite}"); fi
first=10000
if [[ $budget == multiscale ]]; then
    train+=(--parent "${PARENT:?50k dual-camera checkpoint}")
    first=60000
fi
last=$(python -m recipes.integrity)
for ((step=first;step<last+10000;step+=10000)); do
    n=$((step<last ? step : last))
    if [[ ! -s "$OUT/validation-$n.json" ]]; then
        python -m recipes.train "${common[@]}" "${train[@]}" --until "$n"
    fi
    python -m recipes.evaluate "${common[@]}" --protocol dev --step "$n"
done
python -m recipes.evaluate "${common[@]}" --protocol "$protocol" --step "$last"
if [[ $budget != oft || $SUITE == libero_spatial ]]; then
    python -m recipes.evaluate "${common[@]}" --protocol language --step "$last"
fi
touch "$OUT/complete"
