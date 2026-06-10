#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PROJECT_ROOT

TARBALL="${VLA_FLUID_ENV_TARBALL:-${PROJECT_ROOT}/offline_env/vla-fluid-cu128.tar.gz}"
ENV_DIR="${VLA_FLUID_ENV_DIR:-${PROJECT_ROOT}/offline_env/vla-fluid-env}"

if [[ ! -f "${TARBALL}" ]]; then
  echo "Missing offline environment archive: ${TARBALL}" >&2
  echo "Copy offline_env/vla-fluid-cu128.tar.gz into this project first." >&2
  exit 1
fi

if [[ ! -x "${ENV_DIR}/bin/python" ]]; then
  mkdir -p "${ENV_DIR}"
  tar -xzf "${TARBALL}" -C "${ENV_DIR}"
fi

if [[ -x "${ENV_DIR}/bin/conda-unpack" ]]; then
  "${ENV_DIR}/bin/conda-unpack"
fi

export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"

"${ENV_DIR}/bin/python" - <<'VERIFY_PY'
import os
import torch
import genesis as gs
from transformers import AutoConfig, AutoProcessor

root = os.environ["PROJECT_ROOT"]
model_dir = os.path.join(root, "checkpoints", "openvla-7b")

print("python ok")
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
print("genesis", gs.__version__)

if not os.path.isdir(model_dir):
    raise SystemExit(f"Missing OpenVLA checkpoint: {model_dir}")

cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
proc = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
print("openvla config", type(cfg).__name__)
print("openvla processor", type(proc).__name__)
VERIFY_PY

cat <<EOF

Offline environment is ready.

Use it with:
  source "${ENV_DIR}/bin/activate"
  export PYOPENGL_PLATFORM=egl

Or call Python directly:
  "${ENV_DIR}/bin/python" scripts/collect_genesis_3d_demo.py

EOF
