#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"
PYTHON_BIN="${VLA_FLUID_PYTHON:-python}"
args=(--config "${TRAIN_CONFIG:-configs/train_openvla_lora.yaml}")
if [[ -n "${MAX_SAMPLES:-}" ]]; then
  args+=(--max-samples "${MAX_SAMPLES}")
fi
if [[ -n "${MAX_STEPS:-}" ]]; then
  args+=(--max-steps "${MAX_STEPS}")
fi
if [[ -n "${DRY_RUN:-}" ]]; then
  args+=(--dry-run)
fi
"${PYTHON_BIN}" -m models.openvla_lora_finetune "${args[@]}"
