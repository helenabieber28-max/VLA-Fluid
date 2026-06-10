# 4xH200 Cloud Runbook

This project is intended to run the heavy workload on a 4x NVIDIA H200 cloud node. The local/container result is only an environment and code checkpoint.

## Hardware Assumption

- 4x NVIDIA H200 SXM GPUs
- CUDA driver compatible with CUDA 12.8 wheels
- Conda environment: `vla-fluid`
- OpenVLA-7B checkpoint under `checkpoints/openvla-7b/`

## Environment

Online setup:

```bash
cd /path/to/VLA-Fluid
./scripts/setup_env.sh
conda activate vla-fluid
```

Offline setup for the no-network 4xH200 container:

```bash
cd /path/to/VLA-Fluid
./scripts/setup_env_offline.sh
source offline_env/vla-fluid-env/bin/activate
export PYOPENGL_PLATFORM=egl
```

Both paths should pass:

```bash
python -m pip check
python - <<'PY'
import torch, genesis as gs
from transformers import AutoConfig, AutoProcessor
print(torch.__version__, torch.version.cuda, torch.cuda.is_available())
print(gs.__version__)
print(type(AutoConfig.from_pretrained('checkpoints/openvla-7b', trust_remote_code=True, local_files_only=True)).__name__)
print(type(AutoProcessor.from_pretrained('checkpoints/openvla-7b', trust_remote_code=True, local_files_only=True)).__name__)
PY
```

The offline path requires `offline_env/vla-fluid-cu128.tar.gz` and `checkpoints/openvla-7b/` to be copied with the project.

## Single 3D Demo

```bash
python scripts/collect_genesis_3d_demo.py \
  --seed 2026 \
  --target-fill 0.70 \
  --output-dir data/genesis_3d_demos/demo_000
```

H200 SM90 note: if Genesis/quadrants reports `Failed to load graph_do_while condition kernel fatbin (CUDA error 200)`, the installed wheel is missing the SM90 condition-kernel fatbin for the rigid graph constraint solver. The current smoke-test collector uses `gs.materials.Kinematic()` and records `genesis_mode=kinematic_render_only_smoke_test`, so it validates cloud rendering/data output without invoking that rigid solver path. Full rigid-physics experiments still require an SM90-compatible Genesis/quadrants build.

## 4-GPU Batch Collection

For the current smoke test, generate only one example:

```bash
NUM_DEMOS=1 GPUS=0 WORKERS_PER_GPU=1 \
  ./scripts/cloud_h200_collect.sh
```

Use `NUM_DEMOS`, not `NUM_DEMOs`. With one demo, the batch script uses the midpoint target fill 0.70.

After the video and saved trajectory look correct, scale to the full 4xH200 run:

```bash
NUM_DEMOS=256 GPUS=0,1,2,3 WORKERS_PER_GPU=1 \
  ./scripts/cloud_h200_collect.sh
```

Output:

```text
data/genesis_3d_demos_h200/demo_00000/
data/genesis_3d_demos_h200/demo_00001/
...
data/genesis_3d_demos_h200/manifest.jsonl
data/genesis_3d_demos_h200/dataset_summary.json
```

Each demo directory contains:

- `genesis_robot_collection.mp4`
- `frames/frame_*.jpg`
- `episode.npz`
- `trajectory.jsonl`
- `vla_steps.jsonl`
- `summary.json`

The batch root also contains:

- `manifest.jsonl`: all per-timestep VLA samples, with image paths relative to the batch root
- `dataset_summary.json`: demo count, step count, success rate, spill rate, and per-demo summaries

For storage-light smoke tests, set `NO_STEP_FRAMES=1` when calling `scripts/cloud_h200_collect.sh`; this keeps the MP4 and numeric records but leaves `image` as null in the JSONL samples. Formal VLA collection should omit `NO_STEP_FRAMES` so each timestep has an image.

## OpenVLA LoRA Fine-Tuning

After `manifest.jsonl` is ready, run the data loader smoke test first:

```bash
DRY_RUN=1 MAX_SAMPLES=32 VLA_FLUID_PYTHON=offline_env/vla-fluid-env/bin/python \
  ./scripts/train_openvla_lora.sh
```

Then run a short training smoke:

```bash
MAX_STEPS=20 VLA_FLUID_PYTHON=offline_env/vla-fluid-env/bin/python \
  ./scripts/train_openvla_lora.sh
```

Full/default training is configured in `configs/train_openvla_lora.yaml` and writes adapters plus metrics to `outputs/openvla_lora_fluid_h200/`. The current offline env has `peft==0.19.1` with `transformers==4.40.1`, which is incompatible; use the in-repo manual LoRA trainer instead of importing `peft`.

The first 300-step run has completed with eval loss about 0.50, action MAE about 0.00475, and action-token accuracy about 84.4%. Generate report figures with:

```bash
NUM_SAMPLES=128 NUM_VISUALS=12 VLA_FLUID_PYTHON=offline_env/vla-fluid-env/bin/python \
  ./scripts/report_openvla_lora.sh
```

Report artifacts are under `outputs/openvla_lora_fluid_h200/report/`. For a stricter run, use `configs/train_openvla_lora_episode_holdout.yaml`, which splits validation by `demo_id` instead of random timesteps.

The episode-heldout run has completed with eval loss about 1.87, action MAE about 0.03997, and action-token accuracy about 46.9%. A true closed-loop smoke evaluator is also available:

```bash
TARGETS=0.70 SAVE_VIDEO=1 VLA_FLUID_PYTHON=offline_env/vla-fluid-env/bin/python \
  ./scripts/eval_openvla_closed_loop.sh
```

Current closed-loop smoke result for the episode-heldout adapter: target 0.70, final fill 0.631, error 0.069, no spill, not successful under the 0.05 tolerance. This means closed-loop evaluation is implemented, but the policy is not fully solved yet.


## 4090/H200 Benchmark

A same-config OpenVLA LoRA benchmark is included so the final report can show whether the H200 container improves throughput and iteration speed.

Current same-config benchmark results:

```text
RTX 4090: samples/s 8.40, optimizer steps/s 1.08, mean GPU0 util 84.4%, peak GPU0 memory 17.9 GB
H200:     samples/s 14.75, optimizer steps/s 1.89, mean GPU0 util 50.7%, peak GPU0 memory 16.5 GB
Speedup:  H200 is about 1.76x faster for this short single-GPU LoRA benchmark.
```

Note: the benchmark currently uses only `cuda:0`. On a 4xH200 node, raw `nvidia-smi` averages across all four GPUs can look low because GPU1-3 are idle. Use GPU0 trace or the regenerated comparison plot for reporting.

Run the matching H200 benchmark:

```bash
cd /path/to/VLA-Fluid
VLA_FLUID_PYTHON=offline_env/vla-fluid-env/bin/python \
BENCHMARK_OUTPUT_DIR=outputs/benchmarks/h200_openvla_lora_dagger_balanced \
BENCHMARK_OPT_STEPS=10 \
BENCHMARK_MAX_SAMPLES=256 \
BENCHMARK_NUM_WORKERS=2 \
./scripts/benchmark_openvla_lora.sh
```

Then generate the comparison plot:

```bash
offline_env/vla-fluid-env/bin/python scripts/plot_benchmark_comparison.py \
  --benchmarks \
  outputs/benchmarks/rtx4090_openvla_lora_dagger_balanced/benchmark.json \
  outputs/benchmarks/h200_openvla_lora_dagger_balanced/benchmark.json \
  --labels "RTX 4090" "H200" \
  --output outputs/benchmarks/openvla_lora_4090_vs_h200.png
```

The benchmark records `benchmark.json`, `gpu_trace.csv`, samples/s, optimizer steps/s, GPU utilization, power draw, and peak memory. Use the generated plot in the presentation instead of only reporting a training loss.

## DAgger On H200

DAgger is the best place to use the cloud node because it is iterative: policy rollout, expert relabeling, adapter retraining, and closed-loop evaluation. Current round1 was only target 0.70 and 60 correction samples.

Run a larger H200 collection/evaluation round by expanding targets:

```bash
TARGETS=0.60,0.70,0.80 SAVE_VIDEO=1 VLA_FLUID_PYTHON=offline_env/vla-fluid-env/bin/python \
./scripts/eval_openvla_closed_loop.sh
```

Then collect policy-visited correction samples and retrain balanced DAgger using the existing scripts:

```bash
VLA_FLUID_PYTHON=offline_env/vla-fluid-env/bin/python ./scripts/collect_openvla_dagger.sh
TRAIN_CONFIG=configs/train_openvla_lora_dagger_round1_balanced.yaml \
VLA_FLUID_PYTHON=offline_env/vla-fluid-env/bin/python ./scripts/train_openvla_lora.sh
```

After retraining, rerun closed-loop evaluation and regenerate the before/after comparison video.

## Robot Template Guidance

The current script uses a Genesis primitive arm as a fast smoke-test template. It is not the best final robot model. For the report and final cloud run, use a standard manipulator asset:

- Preferred for manipulation papers: Franka Panda (`genesis/assets/xml/franka_sim/franka_panda_0.xml`)
- Industrial alternative: UR5e (`genesis/assets/xml/universal_robots_ur5e/ur5e.xml`)

The primitive arm remains useful only for checking rendering, camera, dataset output, and cloud scheduling.

## OpenVLA LoRA Direction

After collecting enough 3D demonstrations, convert each step to image + instruction + action records and fine-tune OpenVLA-7B with LoRA on the 4xH200 node. Keep the base model local under `checkpoints/openvla-7b/` and save only adapters/checkpoints plus evaluation metrics.

Current status: OpenVLA-7B manual LoRA fine-tuning has completed for both random timestep and episode-heldout settings. Closed-loop evaluation and DAgger round1 are implemented. The remaining H200 work is to rerun the same benchmark/DAgger loop at larger scale and produce the 4090/H200 comparison plot.
