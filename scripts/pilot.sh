#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export DATA_ROOT=${DATA_ROOT:-data/pai-small}
export CONFIG=${CONFIG:-configs/3090.json}
export NPROC=${NPROC:-3}
python -m foundation4d.prepare --source "$DATA_ROOT" --config "$CONFIG" --seconds 6 --fps 2
python -m foundation4d.label --source "$DATA_ROOT" --config "$CONFIG" --device cuda
python -m pytest -q
python tools/server_smoke.py --data "$DATA_ROOT" --config "$CONFIG" --gpu-render
STAGE=perception RUN=runs/perception STEPS=2000 bash scripts/train.sh
STAGE=temporal RUN=runs/temporal STEPS=500 INITIALIZE=runs/perception/last.pt bash scripts/train.sh
STAGE=gaussian RUN=runs/gaussian STEPS=100 INITIALIZE=runs/temporal/last.pt bash scripts/train.sh
STAGE=joint RUN=runs/joint STEPS=200 INITIALIZE=runs/gaussian/last.pt bash scripts/train.sh
python -m foundation4d.evaluate --data "$DATA_ROOT" --checkpoint runs/joint/last.pt --output runs/joint/validation.json
