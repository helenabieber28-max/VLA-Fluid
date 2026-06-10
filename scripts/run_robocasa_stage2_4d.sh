#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ZICHEN_ROOT="$(cd "${PROJECT_ROOT}/../../.." && pwd)"
cd "${PROJECT_ROOT}"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

GIFT_WAM_ROOT="${GIFT_WAM_ROOT:-${ZICHEN_ROOT}/CoRL2026/GIFT-WAM}"
ROBOCASA_ROOT="${ROBOCASA_ROOT:-${ZICHEN_ROOT}/sim/robocasa}"
ROBOSUITE_ROOT="${ROBOSUITE_ROOT:-${ZICHEN_ROOT}/sim/robosuite}"
DATA_ROOT="${ROBOCASA_DATA_ROOT:-${ROBOCASA_ROOT}/datasets/v1.0}"

TASK="${ROBOCASA_TASK:-PickPlaceCabinetToCounter}"
TASK_TYPE="${ROBOCASA_TASK_TYPE:-atomic}"
SPLIT="${ROBOCASA_SPLIT:-pretrain}"
EPISODE="${ROBOCASA_EPISODE:-0}"
SEED="${ROBOCASA_SEED:-7}"

HEIGHT="${ROBOCASA_HEIGHT:-256}"
WIDTH="${ROBOCASA_WIDTH:-256}"
MAX_STEPS="${ROBOCASA_MAX_STEPS:-}"
FLOW_CLIP_START="${FLOW_CLIP_START:-40}"
FLOW_NUM_FRAMES="${FLOW_NUM_FRAMES:-60}"
FLOW_HEIGHT="${FLOW_HEIGHT:-480}"
FLOW_WIDTH="${FLOW_WIDTH:-640}"
FLOW_FPS="${FLOW_FPS:-12}"

OUT_ROOT="${ROBOCASA_OUT_ROOT:-outputs/robocasa_stage2/h200_rollouts}"
FLOW_OUT_DIR="${FLOW_OUT_DIR:-outputs/robocasa_stage2/h200_pointworld_flow}"
ROLLOUT_DIR="${OUT_ROOT}/${TASK}/state/episode_$(printf "%06d" "${EPISODE}")"

ROBOCASA_PYTHON="${ROBOCASA_PYTHON:-python}"
PY_CMD=("${ROBOCASA_PYTHON}")

export PYTHONPATH="${GIFT_WAM_ROOT}/src:${ROBOCASA_ROOT}:${ROBOSUITE_ROOT}:${PYTHONPATH:-}"
mkdir -p "${OUT_ROOT}" "${FLOW_OUT_DIR}"

echo "[1/3] GPU"
nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv,noheader || true

echo "[2/3] RoboCasa state replay + dynamic teacher-view rollout"
ROLLOUT_ARGS=(
  "${GIFT_WAM_ROOT}/scripts/collect_robocasa_rollout_views.py"
  --data-root "${DATA_ROOT}"
  --split "${SPLIT}"
  --task-type "${TASK_TYPE}"
  --task "${TASK}"
  --episode "${EPISODE}"
  --mode state
  --output-root "${OUT_ROOT}"
  --height "${HEIGHT}"
  --width "${WIDTH}"
  --cameras robot0_eye_in_hand robot0_agentview_left robot0_agentview_right robot0_teacherview
  --teacher-sample-policy keyframe
  --teacher-score-policy final
  --teacher-camera-name robot0_teacherview
  --teacher-roi-overlay
  --teacher-topk-debug
  --timing-report
  --seed "${SEED}"
  --overwrite
)
if [[ -n "${MAX_STEPS}" ]]; then
  ROLLOUT_ARGS+=(--max-steps "${MAX_STEPS}")
fi
"${PY_CMD[@]}" "${ROLLOUT_ARGS[@]}"

echo "[3/3] 4D point-world flow export"
"${PY_CMD[@]}" "${GIFT_WAM_ROOT}/scripts/export_robocasa_pointworld_flow_demo.py" \
  --rollout-dir "${ROLLOUT_DIR}" \
  --robocasa-root "${ROBOCASA_ROOT}" \
  --seed-source teacher_rgbd \
  --clip-start "${FLOW_CLIP_START}" \
  --num-frames "${FLOW_NUM_FRAMES}" \
  --height "${FLOW_HEIGHT}" \
  --width "${FLOW_WIDTH}" \
  --fps "${FLOW_FPS}" \
  --output-dir "${FLOW_OUT_DIR}" \
  --overwrite \
  --keep-failed

echo
echo "RoboCasa rollout: ${ROLLOUT_DIR}"
echo "4D flow output: ${FLOW_OUT_DIR}"
