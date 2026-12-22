#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
NPROC=${NPROC:-3}
if [[ -z ${CONFIG:-} && -n ${DATA_ROOT:-} && -f "$DATA_ROOT/train.txt" ]]; then
  CONFIG=$(python - "$DATA_ROOT" <<'PY'
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
clip = (root / "train.txt").read_text().split()[0]
source = json.loads((root / "prepared" / clip / "clip.json").read_text()).get("dataset", "pai")
print("configs/waymo-3090.json" if source == "waymo" else "configs/3090.json")
PY
)
fi
CONFIG=${CONFIG:-configs/waymo-3090.json}
DATASET=$(python -c 'import sys; from foundation4d.config import Config; print(Config.load(sys.argv[1]).dataset)' "$CONFIG")
if [[ $DATASET == waymo ]]; then
  DATA_ROOT=${DATA_ROOT:-data/waymo}
  RUN=${RUN:-runs/waymo-${STAGE:-perception}}
  WINDOW=${WINDOW:-2}
else
  DATA_ROOT=${DATA_ROOT:-data/pai-small}
fi
STAGE=${STAGE:-perception}
RUN=${RUN:-runs/$STAGE}
WINDOW=${WINDOW:-4}
STEPS=${STEPS:-2000}
args=(--config "$CONFIG" --data "$DATA_ROOT" --output "$RUN" --stage "$STAGE" --window "$WINDOW" --steps "$STEPS")
if [[ -n "${INITIALIZE:-}" ]]; then args+=(--initialize "$INITIALIZE"); fi
if [[ -n "${RESUME:-}" ]]; then args+=(--resume "$RESUME"); fi
python -m torch.distributed.run --standalone --nproc_per_node="$NPROC" -m foundation4d.train "${args[@]}" "$@"
