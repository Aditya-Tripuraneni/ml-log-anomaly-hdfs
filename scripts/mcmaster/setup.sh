#!/usr/bin/env bash
# One-time environment setup on grace.cas.mcmaster.ca (run from the repo root,
# after Miniconda is installed and `conda init bash` has been run).
set -euo pipefail

# CUDA build of PyTorch. Match this to the "CUDA Version" shown by `nvidia-smi`
# (e.g. cu126 for CUDA 12.6). Override with: TORCH_INDEX=... bash scripts/mcmaster/setup.sh
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
ENV_NAME="hdfs"

# Make `conda activate` work inside a non-interactive script.
source "$(conda info --base)/etc/profile.d/conda.sh"

if ! conda env list | grep -qE "^${ENV_NAME}\s"; then
    echo "Creating conda env '${ENV_NAME}' (Python 3.12)..."
    conda create -y -n "$ENV_NAME" python=3.12
fi
conda activate "$ENV_NAME"

# Install the GPU torch first so `pip install -e .` sees it as already satisfied
# (pip ignores the CPU-only [tool.uv.sources] pin in pyproject.toml).
pip install --upgrade pip
pip install torch --index-url "$TORCH_INDEX"
pip install -e . pytest

# HDFS_v1 dataset (~1.9 GB extracted); skip if already present.
if [ ! -f data/raw/preprocessed/Event_traces.csv ]; then
    python scripts/download_data.py
fi

# Fail loudly if the GPU is not usable -- training on CPU here would take forever.
python - <<'PY'
import sys
import torch

print("torch", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    sys.exit("ERROR: CUDA not available. Check TORCH_INDEX against nvidia-smi.")
print("device:", torch.cuda.get_device_name(0))
PY

echo "Setup complete."
