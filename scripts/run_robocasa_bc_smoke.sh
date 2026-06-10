#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ZICHEN_ROOT="$(cd "${PROJECT_ROOT}/../../.." && pwd)"
cd "${PROJECT_ROOT}"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export PYTHONPATH="${ZICHEN_ROOT}/CoRL2026/GIFT-WAM/src:${ZICHEN_ROOT}/sim/robocasa:${ZICHEN_ROOT}/sim/robosuite:${PYTHONPATH:-}"
PYTHON_BIN="${ROBOCASA_PYTHON:-/opt/conda/envs/openpi-robocasa/bin/python}"
SOURCE_ROOT="${ROBOCASA_SOURCE_ROOT:-${ZICHEN_ROOT}/sim/robocasa/datasets/v1.0/pretrain/atomic/PickPlaceCabinetToCounter/20250819/lerobot}"
OUT_DIR="${ROBOCASA_BC_OUT_DIR:-outputs/robocasa_stage2/bc_pickplace_cab2counter_smoke}"
ROLLOUT_DIR="${ROBOCASA_BC_ROLLOUT_DIR:-outputs/robocasa_stage2/bc_pickplace_cab2counter_smoke_rollout}"

"${PYTHON_BIN}" models/robocasa_bc_train.py \
  --source-root "${SOURCE_ROOT}" \
  --output-dir "${OUT_DIR}" \
  --epochs "${ROBOCASA_BC_EPOCHS:-3}" \
  --batch-size "${ROBOCASA_BC_BATCH:-1024}" \
  --max-train-episodes "${ROBOCASA_BC_MAX_TRAIN_EPISODES:-8}" \
  --val-episodes "${ROBOCASA_BC_VAL_EPISODES:-2}" \
  --num-workers 0

"${PYTHON_BIN}" models/robocasa_bc_rollout.py \
  --checkpoint "${OUT_DIR}/bc_policy.pt" \
  --source-root "${SOURCE_ROOT}" \
  --output-dir "${ROLLOUT_DIR}" \
  --episode "${ROBOCASA_ROLLOUT_EPISODE:-105}" \
  --max-steps "${ROBOCASA_ROLLOUT_STEPS:-30}" \
  --height "${ROBOCASA_ROLLOUT_HEIGHT:-128}" \
  --width "${ROBOCASA_ROLLOUT_WIDTH:-128}"
