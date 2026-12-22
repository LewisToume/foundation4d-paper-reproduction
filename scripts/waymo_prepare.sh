#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Use a separate environment for the TFRecord reader. Training uses the active PyTorch environment.
env_name=${WAYMO_CONDA_ENV:-foundation4d-waymo-reader}
if ! conda run -n "$env_name" python --version >/dev/null 2>&1; then
  conda create -y -n "$env_name" python=3.10
fi
conda run -n "$env_name" python -m pip install 'tensorflow-cpu==2.13.1' 'numpy==1.24.3' 'scipy==1.10.1' 'opencv-python-headless==4.10.0.84'
conda run -n "$env_name" python -m pip install --no-deps 'waymo-open-dataset-tf-2-12-0==1.6.7'
CUDA_VISIBLE_DEVICES="" conda run --no-capture-output -n "$env_name" python -m foundation4d.waymo "$@"
