#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"
python - <<'PY'
from pathlib import Path
import json
import numpy as np
import yaml

from envs.fluid_kitchen import FluidKitchenConfig, FluidKitchenSim, rollout
from utils.logger import ensure_dir, write_json

root = Path.cwd()
with (root / 'configs/env_fluid.yaml').open('r', encoding='utf-8') as f:
    cfg = FluidKitchenConfig.from_dict(yaml.safe_load(f) or {})
output_dir = ensure_dir(root / 'outputs/sim_smoke')
env = FluidKitchenSim(cfg, seed=7)
rows = [rollout(env, lambda obs, e: e.expert_action()) for _ in range(50)]
metrics = {
    'episodes': len(rows),
    'success_rate': float(np.mean([r['success'] for r in rows])),
    'spill_rate': float(np.mean([r['spilled'] for r in rows])),
    'mean_fill_error': float(np.mean([r['fill_error'] for r in rows])),
    'mean_peak_slosh': float(np.mean([r['peak_slosh'] for r in rows])),
}
write_json(output_dir / 'sim_metrics.json', metrics)
print(json.dumps(metrics, indent=2, sort_keys=True))
print(f'Artifacts written to: {output_dir}')
PY
