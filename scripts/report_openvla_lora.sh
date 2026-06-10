#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"
PYTHON_BIN="${VLA_FLUID_PYTHON:-python}"
args=(--config "${TRAIN_CONFIG:-configs/train_openvla_lora.yaml}")
if [[ -n "${CHECKPOINT:-}" ]]; then
  args+=(--checkpoint "${CHECKPOINT}")
fi
if [[ -n "${REPORT_OUTPUT_DIR:-}" ]]; then
  args+=(--output-dir "${REPORT_OUTPUT_DIR}")
fi
if [[ -n "${NUM_SAMPLES:-}" ]]; then
  args+=(--num-samples "${NUM_SAMPLES}")
fi
if [[ -n "${NUM_VISUALS:-}" ]]; then
  args+=(--num-visuals "${NUM_VISUALS}")
fi
if [[ -n "${SPLIT_MODE:-}" ]]; then
  args+=(--split-mode "${SPLIT_MODE}")
fi
"${PYTHON_BIN}" -m models.openvla_lora_report "${args[@]}"
