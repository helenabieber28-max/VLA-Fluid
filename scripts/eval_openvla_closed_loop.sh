#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"
PYTHON_BIN="${VLA_FLUID_PYTHON:-python}"
args=(--config "${TRAIN_CONFIG:-configs/train_openvla_lora_episode_holdout.yaml}")
if [[ -n "${CHECKPOINT:-}" ]]; then
  args+=(--checkpoint "${CHECKPOINT}")
fi
if [[ -n "${CLOSED_LOOP_OUTPUT_DIR:-}" ]]; then
  args+=(--output-dir "${CLOSED_LOOP_OUTPUT_DIR}")
fi
if [[ -n "${TARGETS:-}" ]]; then
  args+=(--targets "${TARGETS}")
fi
if [[ -n "${MAX_STEPS:-}" ]]; then
  args+=(--max-steps "${MAX_STEPS}")
fi
if [[ -n "${SAVE_VIDEO:-}" ]]; then
  args+=(--save-video)
fi
"${PYTHON_BIN}" -m models.openvla_closed_loop_eval "${args[@]}"
