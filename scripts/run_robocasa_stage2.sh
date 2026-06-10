#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ZICHEN_ROOT="$(cd "${PROJECT_ROOT}/../../.." && pwd)"
cd "${PROJECT_ROOT}"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"

LOCAL_ROBOCASA="${PROJECT_ROOT}/third_party/robocasa"
LOCAL_ROBOSUITE="${PROJECT_ROOT}/third_party/robosuite"
ROBOCASA_ROOT="${ROBOCASA_ROOT:-${ZICHEN_ROOT}/sim/robocasa}"
ROBOSUITE_ROOT="${ROBOSUITE_ROOT:-${ZICHEN_ROOT}/sim/robosuite}"
if [[ -d "${LOCAL_ROBOCASA}/robocasa" && -d "${LOCAL_ROBOSUITE}/robosuite" ]]; then
  ROBOCASA_ROOT="${ROBOCASA_ROOT:-${LOCAL_ROBOCASA}}"
  ROBOSUITE_ROOT="${ROBOSUITE_ROOT:-${LOCAL_ROBOSUITE}}"
fi

export PYTHONPATH="${ROBOCASA_ROOT}:${ROBOSUITE_ROOT}:${PYTHONPATH:-}"
PYTHON_BIN="${VLA_FLUID_PYTHON:-python}"
TASK="${ROBOCASA_TASK:-OpenSingleDoor}"
OUT_DIR="${ROBOCASA_OUT_DIR:-outputs/robocasa_stage2/generated}"
mkdir -p "${OUT_DIR}"

# This is a lightweight RoboCasa smoke entry. The stronger 4D experiment is
# scripts/run_robocasa_stage2_4d.sh, which replays a dataset episode and exports
# point-flow data.
"${PYTHON_BIN}" -m robocasa.demos.demo_tasks \
  --task "${TASK}" \
  --render_offscreen \
  --video_path "${OUT_DIR}"
