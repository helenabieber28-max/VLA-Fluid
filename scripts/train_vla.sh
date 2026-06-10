#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"
python -m models.openvla_tuner --env-config configs/env_fluid.yaml --train-config configs/train_vla.yaml
