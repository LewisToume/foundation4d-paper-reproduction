#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
if [[ ${1:-waymo} == pai ]]; then
  python -m pip install -e '.[dev,render]' 'physical_ai_av[f4d]==0.2.3' ninja
else
  python -m pip install -e '.[dev]'
fi
# Run this on the server after setting HF_HOME and TORCH_HOME on the data disk.
python -c 'import torch; print(torch.__version__, torch.cuda.device_count(), torch.cuda.get_device_name(0))'
