#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
NPROC=${NPROC:-3}
DATA_ROOT=${DATA_ROOT:-data/pai-small}
CONFIG=${CONFIG:-configs/3090.json}
STAGE=${STAGE:-perception}
RUN=${RUN:-runs/$STAGE}
WINDOW=${WINDOW:-4}
STEPS=${STEPS:-2000}
args=(--config "$CONFIG" --data "$DATA_ROOT" --output "$RUN" --stage "$STAGE" --window "$WINDOW" --steps "$STEPS")
if [[ -n "${INITIALIZE:-}" ]]; then args+=(--initialize "$INITIALIZE"); fi
if [[ -n "${RESUME:-}" ]]; then args+=(--resume "$RESUME"); fi
python -m torch.distributed.run --standalone --nproc_per_node="$NPROC" -m foundation4d.train "${args[@]}" "$@"
