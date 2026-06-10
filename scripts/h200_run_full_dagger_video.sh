#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

PYTHON_BIN="${VLA_FLUID_PYTHON:-offline_env/vla-fluid-env/bin/python}"
BASE_CONFIG="${BASE_CONFIG:-configs/train_openvla_lora_episode_holdout.yaml}"
BASE_CKPT="${BASE_CKPT:-outputs/openvla_lora_fluid_episode_holdout/checkpoint_step_000300/manual_lora_adapter.pt}"
DAGGER_ROOT="${DAGGER_ROOT:-data/genesis_3d_demos_h200_dagger_full}"
DAGGER_TRAIN_CONFIG="${DAGGER_TRAIN_CONFIG:-configs/train_openvla_lora_dagger_h200_full.yaml}"
DAGGER_TARGETS="${DAGGER_TARGETS:-0.60,0.70,0.80}"
COLLECT_MAX_STEPS="${COLLECT_MAX_STEPS:-120}"
DAGGER_REPEAT="${DAGGER_REPEAT:-30}"
TRAIN_MAX_STEPS="${TRAIN_MAX_STEPS:-200}"
BEFORE_OUT="${BEFORE_OUT:-outputs/openvla_closed_loop_before_h200_dagger_full}"
AFTER_OUT="${AFTER_OUT:-outputs/openvla_closed_loop_after_h200_dagger_full}"
COMPARISON_NAME="${COMPARISON_NAME:-h200_full_dagger_before_after_target070}"

printf '\n[1/6] Closed-loop video before H200 DAgger\n'
TRAIN_CONFIG="${BASE_CONFIG}" \
CHECKPOINT="${BASE_CKPT}" \
CLOSED_LOOP_OUTPUT_DIR="${BEFORE_OUT}" \
TARGETS="${DAGGER_TARGETS}" \
MAX_STEPS="${COLLECT_MAX_STEPS}" \
SAVE_VIDEO=1 \
VLA_FLUID_PYTHON="${PYTHON_BIN}" \
./scripts/eval_openvla_closed_loop.sh

printf '\n[2/6] Collect policy-visited states and expert DAgger labels\n'
case "${DAGGER_ROOT}" in
  data/genesis_3d_demos_h200_dagger_*|/inspire/*/members/yibo/VLA-Fluid/data/genesis_3d_demos_h200_dagger_*)
    rm -rf "${DAGGER_ROOT}"
    ;;
  *)
    echo "Refusing to remove unexpected DAGGER_ROOT=${DAGGER_ROOT}" >&2
    exit 1
    ;;
esac
TRAIN_CONFIG="${BASE_CONFIG}" \
CHECKPOINT="${BASE_CKPT}" \
DAGGER_OUTPUT_ROOT="${DAGGER_ROOT}" \
TARGETS="${DAGGER_TARGETS}" \
MAX_STEPS="${COLLECT_MAX_STEPS}" \
SAVE_POLICY_VIDEO=1 \
VLA_FLUID_PYTHON="${PYTHON_BIN}" \
./scripts/collect_openvla_dagger.sh

printf '\n[3/6] Build balanced DAgger manifest\n'
"${PYTHON_BIN}" scripts/build_dagger_balanced_manifest.py \
  --dataset-root "${DAGGER_ROOT}" \
  --dagger-repeat "${DAGGER_REPEAT}"

printf '\n[4/6] Continue LoRA training on balanced DAgger data\n'
TRAIN_CONFIG="${DAGGER_TRAIN_CONFIG}" \
MAX_STEPS="${TRAIN_MAX_STEPS}" \
VLA_FLUID_PYTHON="${PYTHON_BIN}" \
./scripts/train_openvla_lora.sh

AFTER_CKPT="outputs/openvla_lora_fluid_dagger_h200_full/checkpoint_step_$(printf '%06d' "${TRAIN_MAX_STEPS}")/manual_lora_adapter.pt"
if [[ ! -f "${AFTER_CKPT}" ]]; then
  AFTER_CKPT="$(find outputs/openvla_lora_fluid_dagger_h200_full -path '*/manual_lora_adapter.pt' -type f | sort | tail -1)"
fi
if [[ -z "${AFTER_CKPT}" || ! -f "${AFTER_CKPT}" ]]; then
  echo "Cannot find trained DAgger checkpoint under outputs/openvla_lora_fluid_dagger_h200_full" >&2
  exit 1
fi
printf 'Using trained checkpoint: %s\n' "${AFTER_CKPT}"

printf '\n[5/6] Closed-loop video after H200 DAgger\n'
TRAIN_CONFIG="${DAGGER_TRAIN_CONFIG}" \
CHECKPOINT="${AFTER_CKPT}" \
CLOSED_LOOP_OUTPUT_DIR="${AFTER_OUT}" \
TARGETS="${DAGGER_TARGETS}" \
MAX_STEPS="${COLLECT_MAX_STEPS}" \
SAVE_VIDEO=1 \
VLA_FLUID_PYTHON="${PYTHON_BIN}" \
./scripts/eval_openvla_closed_loop.sh

printf '\n[6/6] Build before/after comparison video for target 0.70\n'
"${PYTHON_BIN}" scripts/make_closed_loop_comparison.py \
  --left-video "${BEFORE_OUT}/target_0.70_seed_9001/closed_loop.mp4" \
  --right-video "${AFTER_OUT}/target_0.70_seed_9001/closed_loop.mp4" \
  --left-summary "${BEFORE_OUT}/target_0.70_seed_9001/summary.json" \
  --right-summary "${AFTER_OUT}/target_0.70_seed_9001/summary.json" \
  --left-label "Before H200 DAgger: episode-heldout LoRA" \
  --right-label "After H200 DAgger: balanced multi-target" \
  --output-name "${COMPARISON_NAME}"

printf '\n[6b/6] Build clearer presentation render for target 0.60 no-spill comparison\n'
"${PYTHON_BIN}" scripts/render_pouring_presentation.py \
  --left-trajectory "${BEFORE_OUT}/target_0.60_seed_9000/trajectory.jsonl" \
  --right-trajectory "${AFTER_OUT}/target_0.60_seed_9000/trajectory.jsonl" \
  --left-summary "${BEFORE_OUT}/target_0.60_seed_9000/summary.json" \
  --right-summary "${AFTER_OUT}/target_0.60_seed_9000/summary.json" \
  --left-label "Before H200 DAgger: spills/overfills" \
  --right-label "After H200 DAgger: no spill, near target" \
  --output-name "h200_dagger_pouring_clear_target060"

printf '\nDone. Key artifacts:\n'
printf '  Before metrics: %s/closed_loop_metrics.json\n' "${BEFORE_OUT}"
printf '  After metrics:  %s/closed_loop_metrics.json\n' "${AFTER_OUT}"
printf '  Raw Genesis comparison mp4: outputs/comparisons/%s.mp4\n' "${COMPARISON_NAME}"
printf '  Clear presentation mp4: outputs/comparisons/h200_dagger_pouring_clear_target060.mp4\n'
printf '  Clear presentation jpg: outputs/comparisons/h200_dagger_pouring_clear_target060_keyframes.jpg\n'
