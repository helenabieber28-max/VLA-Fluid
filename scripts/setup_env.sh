#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${ENV_NAME:-vla-fluid}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10}"
PYTORCH_INDEX_URL="${PYTORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "Initializing VLA-Fluid environment: ${ENV_NAME}"
cd "${PROJECT_ROOT}"

if ! command -v conda >/dev/null 2>&1; then
  for conda_sh in \
    "${HOME}/miniconda3/etc/profile.d/conda.sh" \
    "${HOME}/anaconda3/etc/profile.d/conda.sh"; do
    if [ -f "${conda_sh}" ]; then
      # shellcheck disable=SC1090
      source "${conda_sh}"
      break
    fi
  done
fi

if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: conda is not available. Please install Miniconda/Anaconda first." >&2
  exit 1
fi

if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  echo "Conda env '${ENV_NAME}' already exists, reusing it."
else
  conda create -n "${ENV_NAME}" "python=${PYTHON_VERSION}" -y
fi

# Some conda activation hooks reference unset backup variables under set -u.
set +u
eval "$(conda shell.bash hook)"
conda activate "${ENV_NAME}"
set -u

python -m pip install --upgrade pip setuptools wheel

echo "Installing PyTorch from ${PYTORCH_INDEX_URL}"
python -m pip install torch==2.8.0+cu128 torchvision==0.23.0+cu128 torchaudio==2.8.0+cu128 --index-url "${PYTORCH_INDEX_URL}"

echo "Installing project dependencies"
python -m pip install -r requirements.txt

echo "Running import smoke test"
python - <<'PYTEST'
import torch
import genesis
import transformers
import accelerate
import ray
import yaml

print("torch:", torch.__version__, "cuda:", torch.cuda.is_available())
print("genesis:", getattr(genesis, "__version__", "unknown"))
print("transformers:", transformers.__version__)
print("accelerate:", accelerate.__version__)
print("ray:", ray.__version__)
print("pyyaml: ok")
PYTEST

echo "Done. Activate with: conda activate ${ENV_NAME}"
