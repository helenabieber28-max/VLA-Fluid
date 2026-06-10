#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export VLA_FLUID_PYTHON="${VLA_FLUID_PYTHON:-python}"

"${VLA_FLUID_PYTHON}" scripts/collect_genesis_3d_batch.py \
  --gpus "${GPUS:-0,1,2,3}" \
  --workers-per-gpu "${WORKERS_PER_GPU:-1}" \
  --num-demos "${NUM_DEMOS:-1}" \
  --output-root "${OUTPUT_ROOT:-data/genesis_3d_demos_h200}" \
  --target-min "${TARGET_MIN:-0.55}" \
  --target-max "${TARGET_MAX:-0.85}" \
  --fps "${FPS:-24}" \
  --instruction "${INSTRUCTION:-Pour water into the target cup to the red target line without spilling.}" \
  ${NO_STEP_FRAMES:+--no-step-frames}
