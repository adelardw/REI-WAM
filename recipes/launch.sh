#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
exec 9>>job.lock
flock -n 9
source /venv/main/bin/activate
export PYTHONPATH="$PWD:$PWD/../run/assets/vjepa2"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
echo $$ > train.pid
trap 'echo $? > exit.status' EXIT
sha256sum --quiet -c code.sha256
python -m unittest discover -s tests -p test_model.py
python -m unittest discover -s tests -p test_policy.py
python -m unittest discover -s tests -p test_schedule.py
python -m recipes.train ../run results "$@"
