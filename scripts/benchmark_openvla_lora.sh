#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON_BIN="${VLA_FLUID_PYTHON:-python}"
CONFIG="${BENCHMARK_CONFIG:-configs/train_openvla_lora_dagger_round1_balanced.yaml}"
OUTPUT_DIR="${BENCHMARK_OUTPUT_DIR:-outputs/benchmarks/openvla_lora_current_gpu}"
OPT_STEPS="${BENCHMARK_OPT_STEPS:-10}"
MAX_SAMPLES="${BENCHMARK_MAX_SAMPLES:-512}"
NUM_WORKERS="${BENCHMARK_NUM_WORKERS:-2}"
exec "$PYTHON_BIN" models/openvla_lora_benchmark.py \
  --config "$CONFIG" \
  --output-dir "$OUTPUT_DIR" \
  --optimizer-steps "$OPT_STEPS" \
  --max-samples "$MAX_SAMPLES" \
  --num-workers "$NUM_WORKERS"
