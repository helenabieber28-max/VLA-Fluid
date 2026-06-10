# OpenVLA LoRA Fluid Results

## Status

This is the first-stage OpenVLA LoRA fine-tuning result on the Genesis timestep dataset. It verifies that the VLA data path is working:

```text
image + language instruction + timestep state -> OpenVLA action token -> normalized angular velocity
```

It is not the final closed-loop robot policy evaluation yet. The current 300-step run uses timestep-level random validation, so it is best interpreted as an action-imitation sanity check and initial fine-tuning result. Episode-level heldout training is now supported by `configs/train_openvla_lora_episode_holdout.yaml`.

## Dataset

```text
data/genesis_3d_demos_h200/manifest.jsonl
```

- Demos: 256
- Timestep samples: 24194
- Train samples in the 300-step run: 21774
- Val samples in the 300-step run: 2420
- Input image tensor after OpenVLA processor: `6 x 224 x 224`
- Action: one normalized source-cup angular velocity in `[-1, 1]`

## Training

Command:

```bash
cd /inspire/qb-ilm/project/robot-reasoning/xiangyushun-p-xiangyushun/zichen/members/yibo/VLA-Fluid
MAX_STEPS=300 VLA_FLUID_PYTHON=offline_env/vla-fluid-env/bin/python \
  ./scripts/train_openvla_lora.sh
```

Output:

```text
outputs/openvla_lora_fluid_h200/
```

Final adapter:

```text
outputs/openvla_lora_fluid_h200/checkpoint_step_000300/manual_lora_adapter.pt
```

LoRA details:

- Targets: `q_proj`, `v_proj`
- Replaced modules: 64
- Trainable parameters: 4194304
- Trainable fraction: 0.0005558733, about 0.056% of OpenVLA 7B

## 300-Step Result

```json
{
  "final_eval": {
    "action_mae": 0.0047460380010306835,
    "action_mse": 7.746525045249086e-05,
    "loss": 0.5005591487079073,
    "token_accuracy": 0.84375
  },
  "final_step": 300
}
```

Interpretation:

- The action range is `[-1, 1]`, so `action_mae=0.00475` is a small normalized action error.
- `token_accuracy=84.375%` means most exact action bins are predicted correctly.
- The low MAE suggests many remaining token mistakes are near-neighbor action bins rather than large action errors.

## Report Figures

Generated with:

```bash
NUM_SAMPLES=128 NUM_VISUALS=12 VLA_FLUID_PYTHON=offline_env/vla-fluid-env/bin/python \
  ./scripts/report_openvla_lora.sh
```

Artifacts:

```text
outputs/openvla_lora_fluid_h200/loss_curve.png
outputs/openvla_lora_fluid_h200/report/random_timestep_action_scatter.png
outputs/openvla_lora_fluid_h200/report/random_timestep_sample_grid.jpg
outputs/openvla_lora_fluid_h200/report/random_timestep_metrics.json
```

Report metrics on 128 random timestep samples:

```json
{
  "action_mae": 0.03609889643848874,
  "action_mse": 0.03766263306624662,
  "loss": 0.6078838160731266,
  "token_accuracy": 0.7734375
}
```

The report run reloads the saved adapter from disk and performs a separate random-sample check, so its metrics are not expected to exactly match the training script's final validation batch.

## Next Step

Run stricter episode-level heldout fine-tuning:

```bash
TRAIN_CONFIG=configs/train_openvla_lora_episode_holdout.yaml \
MAX_STEPS=300 VLA_FLUID_PYTHON=offline_env/vla-fluid-env/bin/python \
  ./scripts/train_openvla_lora.sh
```

Then compare:

- timestep-level validation result
- episode-level heldout result
- closed-loop rollout in `FluidKitchenSim` or Genesis render replay

## Episode-Heldout Result

The stricter episode-heldout run is complete. It uses `configs/train_openvla_lora_episode_holdout.yaml`, which validates on complete held-out `demo_id`s rather than random timesteps from all demos.

Output:

```text
outputs/openvla_lora_fluid_episode_holdout/
```

Final result:

```json
{
  "final_eval": {
    "action_mae": 0.039971163496375084,
    "action_mse": 0.008304210226320663,
    "loss": 1.8689729431644082,
    "token_accuracy": 0.46875
  },
  "final_step": 300
}
```

Interpretation: this is a more realistic generalization check than the random timestep split. The drop from 84.4% token accuracy to 46.9% token accuracy is expected because the validation set contains full unseen episodes. The action MAE is still moderate on a `[-1, 1]` action range, but this result shows the policy is less robust to unseen episode distributions.

## Closed-Loop Smoke Result

A true closed-loop evaluator has been added:

```text
models/openvla_closed_loop_eval.py
scripts/eval_openvla_closed_loop.sh
```

This evaluator does the online control loop:

```text
current FluidKitchenSim state -> Genesis render -> OpenVLA image+instruction inference -> action -> env.step(action)
```

Episode-heldout adapter closed-loop smoke:

```bash
TARGETS=0.70 SAVE_VIDEO=1 VLA_FLUID_PYTHON=offline_env/vla-fluid-env/bin/python \
  ./scripts/eval_openvla_closed_loop.sh
```

Result:

```json
{
  "target_fill": 0.7,
  "final_fill": 0.6307116520498246,
  "fill_error": 0.06928834795017536,
  "success": false,
  "spilled": false,
  "steps": 120
}
```

Artifacts:

```text
outputs/openvla_closed_loop_episode_holdout/closed_loop_metrics.json
outputs/openvla_closed_loop_episode_holdout/target_0.70_seed_9000/closed_loop.mp4
outputs/openvla_closed_loop_episode_holdout/target_0.70_seed_9000/trajectory.jsonl
```

Interpretation: closed-loop evaluation is now implemented and runnable, but the policy is not solved yet. The smoke rollout did not spill, but it underfilled the target cup and missed the success tolerance. This is the expected next research problem: offline action imitation is not the same as stable closed-loop control.
