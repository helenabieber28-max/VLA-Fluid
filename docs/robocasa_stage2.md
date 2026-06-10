# Stage 2: RoboCasa 4D Robot Manipulation Demonstration

## Why This Stage Exists

Stage 1 is the VLA/DAgger learning loop: synthetic demonstrations, OpenVLA LoRA, episode-heldout evaluation, closed-loop rollout, H200 throughput comparison, and DAgger. Its visual renderer is intentionally lightweight, so it is not ideal as the final presentation video.

Stage 2 adds RoboCasa as the polished embodied-simulation layer. RoboCasa gives a real kitchen scene, robot arm, object/fixture geometry, dynamic camera viewpoints, and timestep rollout. The stronger artifact is not just an MP4: it also exports PointWorld-style 4D data, where stable 3D point IDs move over time.

## Confirmed Local Environment

Complete RoboCasa source and datasets are available outside the submit folder:

```text
/inspire/qb-ilm/project/robot-reasoning/xiangyushun-p-xiangyushun/zichen/sim/robocasa
/inspire/qb-ilm/project/robot-reasoning/xiangyushun-p-xiangyushun/zichen/sim/robosuite
```

The submit folder contains scripts and artifacts under `members/yibo/VLA-Fluid`. A partial `third_party/robocasa` copy exists, but the official experiment scripts default to the complete `sim/robocasa` and `sim/robosuite` paths. The environment that worked for rendering is:

```text
/opt/conda/envs/openpi-robocasa/bin/python
```

## Main Script

```bash
./scripts/run_robocasa_stage2_4d.sh
```

The script does two things:

1. Replays a RoboCasa LeRobot episode in state mode and renders robot cameras plus a dynamic teacher-view camera.
2. Exports a PointWorld-style 4D flow demo: `scene_flows[t]` stores stable 3D point positions, and motion is `scene_flows[t+1] - scene_flows[t]`.

## Smoke Command Already Verified

This command was run successfully on the currently visible RTX 4090 session:

```bash
ROBOCASA_PYTHON=/opt/conda/envs/openpi-robocasa/bin/python \
ROBOCASA_MAX_STEPS=80 \
FLOW_CLIP_START=20 \
FLOW_NUM_FRAMES=20 \
FLOW_HEIGHT=240 \
FLOW_WIDTH=320 \
ROBOCASA_HEIGHT=128 \
ROBOCASA_WIDTH=128 \
./scripts/run_robocasa_stage2_4d.sh
```

Outputs:

```text
outputs/robocasa_stage2/h200_rollouts/PickPlaceCabinetToCounter/state/episode_000000/robot0_teacherview.mp4
outputs/robocasa_stage2/h200_rollouts/PickPlaceCabinetToCounter/state/episode_000000/robot0_teacherview_roi.mp4
outputs/robocasa_stage2/h200_pointworld_flow/robocasa_pointworld_flow_demo.mp4
outputs/robocasa_stage2/h200_pointworld_flow/robocasa_pointworld_flows.h5
outputs/robocasa_stage2/h200_pointworld_flow/summary.json
```

Smoke result from `summary.json`:

```text
status: success
task: PickPlaceCabinetToCounter
clip: frames 20-39
num_frames: 20
num_scene_points: 72047
robot points: 11030
object points: 1387
action points: 900
flow export elapsed: 35.73 sec
```

The rollout timing report shows that 80 replay frames rendered in about 1.62 sec; most wall time came from simulator reset and flow-demo visualization.

## H200 Full Command

Run the same script in the H200 container with higher resolution and longer clips:

```bash
cd /inspire/qb-ilm/project/robot-reasoning/xiangyushun-p-xiangyushun/zichen/members/yibo/VLA-Fluid
ROBOCASA_PYTHON=/opt/conda/envs/openpi-robocasa/bin/python \
ROBOCASA_TASK=PickPlaceCabinetToCounter \
ROBOCASA_EPISODE=0 \
ROBOCASA_HEIGHT=256 \
ROBOCASA_WIDTH=256 \
FLOW_CLIP_START=40 \
FLOW_NUM_FRAMES=150 \
FLOW_HEIGHT=720 \
FLOW_WIDTH=960 \
./scripts/run_robocasa_stage2_4d.sh
```

Expected final artifacts:

```text
outputs/robocasa_stage2/h200_rollouts/PickPlaceCabinetToCounter/state/episode_000000/*.mp4
outputs/robocasa_stage2/h200_rollouts/PickPlaceCabinetToCounter/state/episode_000000/rollout_meta.json
outputs/robocasa_stage2/h200_rollouts/PickPlaceCabinetToCounter/state/episode_000000/timing_report.json
outputs/robocasa_stage2/h200_pointworld_flow/robocasa_pointworld_flow_demo.mp4
outputs/robocasa_stage2/h200_pointworld_flow/robocasa_pointworld_flows.h5
outputs/robocasa_stage2/h200_pointworld_flow/summary.json
```

## Presentation Use

Use Stage 1 to explain the learning pipeline and honest DAgger result. Use Stage 2 for visual credibility: the robot arm, kitchen scene, dynamic viewpoint, and 4D point-flow video make the task easy to understand in a 15-minute presentation.

## Single-Task Training Add-On

The 4D replay video is not claimed as a trained policy. It is a dataset replay and 4D point-flow export. For a real learning loop in Stage 2, the project adds a single-task BC experiment on `PickPlaceCabinetToCounter`.

Executable entrypoints:

```text
models/robocasa_bc_train.py
models/robocasa_bc_rollout.py
scripts/run_robocasa_bc_smoke.sh
scripts/run_robocasa_bc_h200.sh
```

H200 4-GPU command:

```bash
ROBOCASA_PYTHON=/opt/conda/envs/openpi-robocasa/bin/python \
NPROC_PER_NODE=4 \
ROBOCASA_BC_EPOCHS=120 \
ROBOCASA_BC_BATCH=512 \
./scripts/run_robocasa_bc_h200.sh
```

Expected outputs:

```text
outputs/robocasa_stage2/bc_pickplace_cab2counter_h200/benchmark.json
outputs/robocasa_stage2/bc_pickplace_cab2counter_h200/gpu_trace.csv
outputs/robocasa_stage2/bc_pickplace_cab2counter_h200/training_curve.png
outputs/robocasa_stage2/bc_pickplace_cab2counter_h200/gpu_trace.png
outputs/robocasa_stage2/bc_pickplace_cab2counter_h200/bc_policy.pt
outputs/robocasa_stage2/bc_pickplace_cab2counter_h200_rollout/before_after_comparison.mp4
```

`benchmark.json` records distributed world size, global batch size, samples/s, elapsed time, final action MAE/MSE, and summarized GPU utilization. `gpu_trace.csv` stores the raw `nvidia-smi` polling records for visualization.

The rollout comparison is intentionally conservative: it uses recorded `observation.state[t]` as policy input and uses the predicted action to step RoboCasa. This gives a controlled before/after comparison against a random untrained policy without pretending it is a full visual closed-loop VLA.

Local smoke run was verified on the currently visible RTX 4090 session. It trained for 1 epoch on 2 episodes and rendered 5 rollout steps. The trained BC policy reduced mean action MAE on the rendered comparison from 0.16537 for the random policy to 0.12692. This is only a code-path check; use the H200 run for final numbers.
