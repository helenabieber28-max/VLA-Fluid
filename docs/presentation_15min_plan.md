# 15-Minute Presentation Plan

## One-Sentence Thesis

We built a cloud-based simulation-to-VLA pipeline for liquid pouring: generate expert demonstrations in Genesis, fine-tune OpenVLA with LoRA, expose the gap between offline imitation and closed-loop control, then start closing that gap with DAgger.

## What The Project Is For

The goal is not to claim that a robot can already perfectly pour water. The goal is to show a complete cloud robotics learning workflow:

```text
simulation -> scalable data collection -> VLA fine-tuning -> heldout validation -> closed-loop evaluation -> DAgger correction
```

This is valuable because liquid manipulation is hard for fixed scripted policies: the robot must react to fill level, slosh, and timing. A VLA policy is useful because it can connect visual observations and a language goal to continuous control actions.

## 15-Minute Structure

### 0:00-1:30 Problem

- Task: pour liquid to a target line without spilling.
- Why hard: liquid slosh, delayed effects, deformation, and overfill risk.
- Why cloud: many rendered episodes, 7B model fine-tuning, repeated evaluation.

### 1:30-3:00 System Overview

Show the pipeline diagram:

```text
FluidKitchenSim expert controller
        ↓
Genesis rendered robot observations
        ↓
VLA timestep dataset: image + instruction + state + action
        ↓
OpenVLA-7B LoRA action-token fine-tuning
        ↓
random timestep eval / episode-heldout eval / closed-loop eval
        ↓
DAgger correction samples
```

Main point: this is not just training; it is a full experimental loop.

### 3:00-5:00 Dataset

- Dataset is generated, not downloaded.
- 256 demos, 24194 timestep samples.
- Each sample contains:
  - rendered RGB image
  - instruction: pour to target line without spilling
  - timestep/state metadata
  - expert action: normalized cup angular velocity
- Output: `data/genesis_3d_demos_h200/manifest.jsonl`.

### 5:00-7:00 OpenVLA Fine-Tuning

- OpenVLA action prediction is token generation.
- We discretize one continuous action in `[-1, 1]` into OpenVLA action bins.
- Manual LoRA is used because local `peft` and `transformers` versions conflict.
- Only q_proj/v_proj LoRA is trained: 4.19M trainable params, about 0.056% of OpenVLA 7B.

Result on random timestep split:

```text
action MAE: 0.00475
token accuracy: 84.4%
```

Interpretation: the model learned the dataset mapping.

### 7:00-9:00 Why Random Split Is Not Enough

- Random timestep split can share neighboring frames from the same episode across train/val.
- We then run episode-heldout split by `demo_id`.
- Result drops:

```text
action MAE: 0.03997
token accuracy: 46.9%
```

Interpretation: new episode generalization is harder. This is expected and scientifically useful.

### 9:00-11:00 Closed-Loop Evaluation

Offline prediction is not control. So we built a closed-loop evaluator:

```text
render current state -> OpenVLA predicts action -> env.step(action) -> repeat
```

Episode-heldout adapter, target 0.70:

```text
final fill: 0.6307
error: 0.0693
spill: false
success: false
```

Interpretation: it underfills. This exposes the core issue: offline imitation does not automatically become stable closed-loop control.

### 11:00-12:30 Visual Before/After

Show the generated comparison video:

```text
outputs/comparisons/closed_loop_before_after_dagger.mp4
```

Left side: episode-heldout LoRA. It underfills: final 0.6307 for target 0.70.

Right side: balanced DAgger round1. It reaches 0.7578, reduces error from 0.0693 to 0.0578, and avoids spill. It is still not counted as success because the tolerance is 0.05.

This video is the key artifact: it shows the model inside the simulator, not just a loss curve.

### 12:30-14:00 DAgger

DAgger idea:

- Let the current policy run and visit its own states.
- Save those states/images.
- Ask the expert what the correct action should have been.
- Add those correction samples back into training.

Round 1 findings:

- Pure DAgger on only 60 correction samples overcorrected and caused overfill/spill.
- Balanced DAgger mixed original expert data with repeated correction samples and lower learning rate.

Closed-loop comparison at target 0.70:

| Policy | Final fill | Error | Spill | Success |
| --- | --- | --- | --- | --- |
| episode-heldout LoRA | 0.6307 | 0.0693 | no | no |
| pure DAgger round1 | 1.0000 | 0.3000 | yes | no |
| balanced DAgger round1 | 0.7578 | 0.0578 | no | no |

Interpretation: balanced DAgger moved the policy much closer to the target and avoided spill, but it is still just outside the success threshold. This is a meaningful next-step result, not final deployment.

### 14:00-14:30 Cloud Compute Comparison

Why H200 matters:

- OpenVLA-7B LoRA training is GPU-bound.
- Genesis data collection and closed-loop rollouts can be parallelized across GPUs.
- DAgger requires repeated rollout, expert relabeling, retraining, and evaluation.

Current 4090 baseline:

```text
samples/s: 8.40
optimizer steps/s: 1.08
mean GPU util: 84.4%
peak memory: 17.9 GB
```

The H200 container should run the same benchmark command and generate `outputs/benchmarks/openvla_lora_4090_vs_h200.png`.

### 14:30-15:00 What We Learned

- Cloud simulation can generate VLA-format robot data.
- OpenVLA LoRA can learn the action-token mapping.
- Episode-heldout evaluation is necessary; random timestep split is too optimistic.
- Closed-loop evaluation exposes distribution shift.
- DAgger is the right next tool, but it must be balanced with original expert data to avoid overcorrection.


## What To Say If Asked “Why Not Just Train More?”

Training more on the original expert dataset only improves imitation on expert states. The closed-loop policy visits its own states, including states that are slightly off-distribution. DAgger specifically targets that mismatch by collecting expert labels on policy-visited states.

## What To Say If Asked “Is It Solved?”

No. The project has solved the experimental pipeline and demonstrated the first DAgger improvement direction. The current best closed-loop smoke is close but not successful under the 0.05 tolerance. This is an honest research result: the pipeline works, and the next challenge is robust closed-loop control.


## Final Slide: Next Work

- Run H200 benchmark with the same script and generate the 4090/H200 comparison plot.
- Run DAgger on H200 for targets 0.60, 0.70, 0.80 instead of only target 0.70.
- Add action/state history to reduce single-frame ambiguity.
- Evaluate success rate over many closed-loop rollouts, not one smoke episode.


## Revised Two-Stage Packaging

The final presentation should not rely only on the custom liquid-pouring render. Use a two-stage story:

1. **Stage 1: VLA/DAgger liquid-control research loop.** This includes synthetic demonstration generation, OpenVLA LoRA fine-tuning, closed-loop evaluation, H200 throughput comparison, and DAgger. The important result is honest: DAgger reduced spill and mean error but did not solve the task under the 0.05 threshold.
2. **Stage 2: RoboCasa 4D manipulation demonstration.** This provides the polished visual part: a real 3D kitchen, robot arm, camera viewpoint, timestep rollout video, and PointWorld-style 4D flow export. Use `outputs/robocasa_stage2/h200_pointworld_flow/robocasa_pointworld_flow_demo.mp4` as the main visual artifact, and keep `outputs/robocasa_stage2/*teacher_rollout.mp4` as backup visuals.

The Stage 2 smoke run is already closed-loop at the experiment-script level: it replays a RoboCasa episode, builds a keyframe teacher-view trajectory, renders camera videos, and exports `robocasa_pointworld_flows.h5`. The verified short run produced 20 flow frames with 72047 stable 3D scene points and a successful `summary.json`. On H200, rerun the same script with `FLOW_NUM_FRAMES=150 FLOW_HEIGHT=720 FLOW_WIDTH=960` for the final video.

This packaging is stronger than pretending the custom pouring render is mature. The narrative becomes: we first built and diagnosed a VLA learning loop, then moved to RoboCasa for a standard embodied-manipulation visual demonstration.
