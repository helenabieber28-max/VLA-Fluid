#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ZICHEN_ROOT="$(cd "${PROJECT_ROOT}/../../.." && pwd)"
cd "${PROJECT_ROOT}"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${ZICHEN_ROOT}/CoRL2026/GIFT-WAM/src:${ZICHEN_ROOT}/sim/robocasa:${ZICHEN_ROOT}/sim/robosuite:${PYTHONPATH:-}"

PYTHON_BIN="${ROBOCASA_PYTHON:-/opt/conda/envs/openpi-robocasa/bin/python}"
SOURCE_ROOT="${ROBOCASA_SOURCE_ROOT:-${ZICHEN_ROOT}/sim/robocasa/datasets/v1.0/pretrain/atomic/PickPlaceCabinetToCounter/20250819/lerobot}"
OUT_DIR="${ROBOCASA_BC_OUT_DIR:-outputs/robocasa_stage2/bc_pickplace_cab2counter_h200}"
ROLLOUT_DIR="${ROBOCASA_BC_ROLLOUT_DIR:-outputs/robocasa_stage2/bc_pickplace_cab2counter_h200_rollout}"
NPROC="${NPROC_PER_NODE:-4}"
EPOCHS="${ROBOCASA_BC_EPOCHS:-120}"
BATCH="${ROBOCASA_BC_BATCH:-512}"

mkdir -p "${OUT_DIR}" "${ROLLOUT_DIR}"

echo "[1/4] GPU inventory"
nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv,noheader || true

echo "[2/4] Train RoboCasa BC policy (${NPROC} GPU torchrun)"
torchrun --standalone --nproc_per_node="${NPROC}" models/robocasa_bc_train.py \
  --source-root "${SOURCE_ROOT}" \
  --output-dir "${OUT_DIR}" \
  --epochs "${EPOCHS}" \
  --batch-size "${BATCH}" \
  --num-workers "${ROBOCASA_BC_WORKERS:-4}"

echo "[3/4] Render before/after policy videos"
"${PYTHON_BIN}" models/robocasa_bc_rollout.py \
  --checkpoint "${OUT_DIR}/bc_policy.pt" \
  --source-root "${SOURCE_ROOT}" \
  --output-dir "${ROLLOUT_DIR}" \
  --episode "${ROBOCASA_ROLLOUT_EPISODE:-105}" \
  --max-steps "${ROBOCASA_ROLLOUT_STEPS:-160}" \
  --height "${ROBOCASA_ROLLOUT_HEIGHT:-256}" \
  --width "${ROBOCASA_ROLLOUT_WIDTH:-256}" \
  --camera "${ROBOCASA_ROLLOUT_CAMERA:-robot0_agentview_left}"

echo "[4/4] Outputs"
echo "Training: ${OUT_DIR}"
echo "Videos:   ${ROLLOUT_DIR}"
