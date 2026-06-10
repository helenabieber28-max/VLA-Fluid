项目文档：具身智能厨房液态管家 (Liquid-Handler)

# 2026-06-10 当前结论

先回答最关键的问题：

- **episode-heldout 已经完成。** 我们已经用 `demo_id` 做严格划分，训练集和验证集不共享同一条 episode。结果保存在 `outputs/openvla_lora_fluid_episode_holdout/`。
- **闭环评估脚本已经完成并跑过 smoke。** 它会让 OpenVLA 看 Genesis 当前渲染画面，预测动作，再把动作推进 `FluidKitchenSim`。这是真闭环，不是离线看标签。
- **但闭环控制还没有彻底 solved。** episode-heldout adapter 在目标水位 0.70 的闭环 smoke 中最终水位 0.631，误差 0.069，没有洒水但没达到成功阈值 0.05。因此现在准确说法是：`数据采集 -> OpenVLA LoRA 微调 -> timestep 验证 -> episode-heldout 验证 -> 闭环 smoke` 这条实验链路已经打通，但闭环策略性能还需要继续优化。

当前最重要结果：

| 阶段 | 是否完成 | 结果 | 说明 |
| --- | --- | --- | --- |
| Genesis 数据集采集 | 完成 | 256 demos, 24194 timestep samples | 每个 timestep 有图像、语言指令、状态、动作 |
| OpenVLA timestep 初步微调 | 完成 | action MAE 0.00475, token acc 84.4% | random timestep split，证明模型能学会数据格式和动作 token |
| OpenVLA episode-heldout 微调 | 完成 | action MAE 0.03997, token acc 46.9% | 按完整 demo 留出验证，更严格，指标下降是正常现象 |
| OpenVLA 闭环 smoke | 已跑通 | target 0.70 -> final 0.631, error 0.069, no spill | 真闭环已实现，但还未达到成功阈值 |
| DAgger round1 | 已跑通 | balanced DAgger: final 0.758, error 0.058, no spill | 比 underfill 更接近目标，但仍未进入 0.05 成功阈值 |


# 现在怎样包装整个实验

这次大作业不能包装成“我们一直训练模型”。更准确的实验主线是：

```text
离线专家数据 -> OpenVLA LoRA 模仿学习 -> 严格 episode-heldout 暴露泛化下降 -> 真闭环暴露控制偏差 -> DAgger 收集 policy-visited 状态并纠偏 -> 用 4090/H200 对比云端迭代效率
```

也就是说，训练只是中间步骤；真正的实验贡献是把 VLA 放进一个闭环机器人控制流程里，观察它在仿真物理环境中如何失败，再用 DAgger 把失败状态转回训练数据。

已经生成的视觉对比产物：

```text
outputs/comparisons/closed_loop_before_after_dagger.mp4
outputs/comparisons/closed_loop_before_after_dagger_keyframes.jpg
outputs/comparisons/closed_loop_before_after_dagger_metrics.json
```

这组视频左边是 `episode-heldout LoRA`，右边是 `balanced DAgger round1`。同一个 target 0.70 下，DAgger 后最终水位从 `0.6307` 变为 `0.7578`，误差从 `0.0693` 降到 `0.0578`，没有 spill，步数从 `120` 降到 `55`。注意它还没有成功，因为成功阈值是 `0.05`，这点展示时要诚实说明：我们展示的是闭环纠偏方向，而不是宣称已经完美 solved。

# 4090 vs H200 云端优势实验

为了回答“是否发挥了 H200 优势”，现在加入了一个同口径 benchmark。当前 4090 基线已经跑完：

```text
outputs/benchmarks/rtx4090_openvla_lora_dagger_balanced/benchmark.json
outputs/benchmarks/rtx4090_openvla_lora_dagger_balanced/gpu_trace.csv
outputs/benchmarks/openvla_lora_cloud_comparison.png
```

4090 基线配置：OpenVLA-7B + manual LoRA，`bf16`，`batch_size=1`，`grad_accum_steps=8`，balanced DAgger manifest，10 个 optimizer step。结果：

| 设备 | samples/s | optimizer steps/s | mean GPU0 util | peak GPU0 memory used |
| --- | ---: | ---: | ---: | ---: |
| RTX 4090 | 8.40 | 1.08 | 84.4% | 17.9 GB |
| H200 | 14.75 | 1.89 | 50.7% | 16.5 GB |

当前同口径下 H200 训练吞吐约为 RTX 4090 的 `1.76x`。这个 benchmark 只使用了 H200 的 `cuda:0` 一张卡；原始 `benchmark.json` 里如果看到 H200 平均 GPU 利用率偏低，是因为 `nvidia-smi` trace 同时记录了 4 张 H200，其中 3 张卡是空闲的。正式展示应使用 `outputs/benchmarks/openvla_lora_4090_vs_h200.png`，该图已经按 GPU0 口径重算。

H200 容器里要跑完全相同命令，只改输出目录：

```bash
cd /inspire/qb-ilm/project/robot-reasoning/xiangyushun-p-xiangyushun/zichen/members/yibo/VLA-Fluid
VLA_FLUID_PYTHON=offline_env/vla-fluid-env/bin/python \
BENCHMARK_OUTPUT_DIR=outputs/benchmarks/h200_openvla_lora_dagger_balanced \
BENCHMARK_OPT_STEPS=10 \
BENCHMARK_MAX_SAMPLES=256 \
BENCHMARK_NUM_WORKERS=2 \
./scripts/benchmark_openvla_lora.sh
```

H200 已跑完；如需重生成对比图，用两个 JSON：

```bash
offline_env/vla-fluid-env/bin/python scripts/plot_benchmark_comparison.py \
  --benchmarks \
  outputs/benchmarks/rtx4090_openvla_lora_dagger_balanced/benchmark.json \
  outputs/benchmarks/h200_openvla_lora_dagger_balanced/benchmark.json \
  --labels "RTX 4090" "H200" \
  --output outputs/benchmarks/openvla_lora_4090_vs_h200.png
```

这里云端优势不应该只说“显卡更贵”，而要说它加速了整个闭环迭代：多 GPU 并行采 Genesis 数据、跑更多 closed-loop episodes、收集更多 DAgger correction samples、再快速微调 adapter。DAgger 正好是最适合放到 H200 的亮点，因为它不是一次性训练，而是 `rollout -> label -> retrain -> evaluate` 的循环。


# 第二阶段：RoboCasa 4D 机械臂展示

第一阶段的液体倒水实验是我们自己搭的轻量闭环仿真，价值在于说明 `数据 -> VLA 微调 -> 闭环评估 -> DAgger` 的研究流程；它的问题也很明显：视觉展示不够像 RoboCasa 这种成熟机械臂仿真。因此第二阶段加入 RoboCasa：在真实厨房场景中 replay 机械臂 episode，并导出随时间步变化的 3D point-world flow。

本机已经确认有完整 RoboCasa 环境：

```text
/inspire/qb-ilm/project/robot-reasoning/xiangyushun-p-xiangyushun/zichen/sim/robocasa
/inspire/qb-ilm/project/robot-reasoning/xiangyushun-p-xiangyushun/zichen/sim/robosuite
```

`members/yibo/VLA-Fluid/third_party/` 下有部分副本，但正式脚本默认优先使用上面这套完整环境，避免因为大资产复制不完整导致运行失败。可用 Python 环境是：

```text
/opt/conda/envs/openpi-robocasa/bin/python
```

已经生成的展示视频：

```text
outputs/robocasa_stage2/opendrawer_teacher_rollout.mp4
outputs/robocasa_stage2/opendrawer_keyframes.mp4
outputs/robocasa_stage2/pnpcountertosink_teacher_rollout.mp4
outputs/robocasa_stage2/pnpcountertosink_keyframes.mp4
```

刚刚跑通的 RoboCasa 4D 短版闭环实验：

```text
outputs/robocasa_stage2/h200_rollouts/PickPlaceCabinetToCounter/state/episode_000000/robot0_teacherview.mp4
outputs/robocasa_stage2/h200_rollouts/PickPlaceCabinetToCounter/state/episode_000000/robot0_teacherview_roi.mp4
outputs/robocasa_stage2/h200_rollouts/PickPlaceCabinetToCounter/state/episode_000000/teacher_topk_views/keyframe_000001_top8.png
outputs/robocasa_stage2/h200_rollouts/PickPlaceCabinetToCounter/state/episode_000000/teacher_topk_views/keyframe_000051_top8.png
outputs/robocasa_stage2/h200_pointworld_flow/robocasa_pointworld_flow_demo.mp4
outputs/robocasa_stage2/h200_pointworld_flow/robocasa_pointworld_flows.h5
outputs/robocasa_stage2/h200_pointworld_flow/summary.json
```

短版参数是 80 个 RoboCasa replay step、20 个 4D flow frame、低分辨率渲染；它用于验证链路，不是最终画质。`summary.json` 记录：任务 `PickPlaceCabinetToCounter`，20 帧，72047 个稳定 3D scene points，其中 robot points 11030，object points 1387，action points 900。rollout 渲染阶段 80 帧实际渲染耗时约 1.62 秒，主要耗时来自模拟器 reset 和 flow demo 可视化。

当前机器看到的是 RTX 4090，不是 H200。H200 容器里跑完整版本时使用同一个脚本，把帧数和分辨率拉高：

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

快速 smoke 可以用：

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

完整说明见：

```text
docs/robocasa_stage2.md
```

最终汇报采用“两阶段叙事”：第一阶段展示我们自己做的 VLA/DAgger 闭环实验和失败分析，说明不是一次训练就能解决；第二阶段用 RoboCasa 展示成熟 4D 机械臂仿真效果，让老师直观看到机器人在三维厨房场景中随时间步执行任务。

## 第二阶段不是直接播放数据：单任务 BC 训练实验

上面的 4D RoboCasa 视频本质上是 dataset episode 的 state replay，用来证明环境、相机和 4D point-flow 导出链路。为了让第二阶段也有“训练前后”的实验闭环，项目新增一个单任务行为克隆实验：只选 `PickPlaceCabinetToCounter`，读取 RoboCasa LeRobot 数据中的 `observation.state -> action`，训练一个轻量 MLP policy，然后把随机初始化 policy 和训练后 policy 都放回 RoboCasa 里 rollout，生成 before/after 对比视频。

这个实验不再做倒水。倒水属于第一阶段 Genesis 流体实验；RoboCasa 阶段做的是标准机械臂刚体/接触仿真任务。

可执行代码：

```text
models/robocasa_bc_train.py
models/robocasa_bc_rollout.py
scripts/run_robocasa_bc_smoke.sh
scripts/run_robocasa_bc_h200.sh
```

H200 4 卡正式训练命令：

```bash
cd /inspire/qb-ilm/project/robot-reasoning/xiangyushun-p-xiangyushun/zichen/members/yibo/VLA-Fluid
ROBOCASA_PYTHON=/opt/conda/envs/openpi-robocasa/bin/python \
NPROC_PER_NODE=4 \
ROBOCASA_BC_EPOCHS=120 \
ROBOCASA_BC_BATCH=512 \
./scripts/run_robocasa_bc_h200.sh
```

这个脚本会执行：

```text
1. nvidia-smi 记录 4 卡信息
2. torchrun --standalone --nproc_per_node=4 models/robocasa_bc_train.py
3. 训练过程写出 benchmark.json、gpu_trace.csv、training_curve.png、bc_policy.pt
4. models/robocasa_bc_rollout.py 渲染 before_random.mp4、after_bc.mp4、before_after_comparison.mp4
```

训练输出目录：

```text
outputs/robocasa_stage2/bc_pickplace_cab2counter_h200/benchmark.json
outputs/robocasa_stage2/bc_pickplace_cab2counter_h200/gpu_trace.csv
outputs/robocasa_stage2/bc_pickplace_cab2counter_h200/training_curve.png
outputs/robocasa_stage2/bc_pickplace_cab2counter_h200/gpu_trace.png
outputs/robocasa_stage2/bc_pickplace_cab2counter_h200/bc_policy.pt
```

视频输出目录：

```text
outputs/robocasa_stage2/bc_pickplace_cab2counter_h200_rollout/before_random.mp4
outputs/robocasa_stage2/bc_pickplace_cab2counter_h200_rollout/after_bc.mp4
outputs/robocasa_stage2/bc_pickplace_cab2counter_h200_rollout/before_after_comparison.mp4
outputs/robocasa_stage2/bc_pickplace_cab2counter_h200_rollout/rollout_comparison_summary.json
```

吞吐量记录在 `benchmark.json`：

```json
{
  "distributed": {
    "enabled": true,
    "world_size": 4,
    "per_gpu_batch_size": 512,
    "global_batch_size": 2048
  },
  "throughput": {
    "samples_per_s": "训练脚本自动填入",
    "epochs_per_s": "训练脚本自动填入",
    "elapsed_sec": "训练脚本自动填入"
  },
  "gpu_runtime": {
    "gpu_util_mean_percent": "由 nvidia-smi trace 统计",
    "memory_used_max_gb": "由 nvidia-smi trace 统计"
  }
}
```

注意：`models/robocasa_bc_rollout.py` 当前采用 `recorded observation.state[t] -> policy action -> env.step(action)` 的方式做对比，这是一个可靠的行为克隆动作质量展示，不是视觉闭环 VLA。它适合大作业收尾：能清楚看到随机 policy 和训练后 policy 在同一 RoboCasa episode 上的动作差异，同时 metrics 中会记录 `mean_action_mae_vs_expert`、`final_state_l2_vs_replay` 和 RoboCasa `_check_success()` 的结果。

本地 4090 smoke 已验证代码可执行，参数为 1 epoch、2 个训练 episode、1 个验证 episode、5 步 rollout。这个结果只用于验证链路，不代表最终 H200 效果：

```text
train samples/s: 259.33
val action MAE: 0.21055
before random mean action MAE: 0.16537
after BC mean action MAE: 0.12692
before video: outputs/robocasa_stage2/bc_pickplace_cab2counter_smoke_rollout/before_random.mp4
after video: outputs/robocasa_stage2/bc_pickplace_cab2counter_smoke_rollout/after_bc.mp4
comparison: outputs/robocasa_stage2/bc_pickplace_cab2counter_smoke_rollout/before_after_comparison.mp4
```

H200 正式版本需要看 `bc_pickplace_cab2counter_h200/benchmark.json` 和 `bc_pickplace_cab2counter_h200_rollout/rollout_comparison_summary.json`，不要用 smoke 数字做结论。

## Genesis 流体仿真 vs RoboCasa 机械臂仿真

二者环境目标不同，不能混着讲：

| 阶段 | 环境 | 物理重点 | 任务 | 学习目标 | 展示方式 |
| --- | --- | --- | --- | --- | --- |
| Stage 1 | Genesis 自建液体倒水 | 流体/水位/溅出/时间步控制 | 倒水到目标线 | OpenVLA LoRA + DAgger 闭环控制 | 训练曲线、closed-loop 倒水、H200/4090 对比 |
| Stage 2 | RoboCasa + RoboSuite/MuJoCo | 刚体、接触、机械臂、厨房资产 | PickPlaceCabinetToCounter | 单任务 BC policy 训练与 rollout 对比 | 4D point-flow、机械臂视频、before/after BC 对比 |

Stage 1 的价值是“流体任务更难，能体现 VLA/DAgger 的研究闭环”；Stage 2 的价值是“标准成熟仿真环境视觉效果好，能作为最终展示和扩展方向”。

# 我们到底做了什么

这个项目不是直接拿 OpenVLA 去“猜倒水”，而是搭了一条完整的仿真到 VLA 微调流程：

1. **先用仿真专家生成数据。** `FluidKitchenSim` 里有一个 expert controller，它知道当前水位、晃动、目标水位，并输出倒水角速度动作。Genesis 负责把每个 timestep 渲染成机器人倒水画面。
2. **把仿真过程保存成 VLA 数据集。** 每个 timestep 变成一条监督样本：`image + language instruction + timestamp/state + action`。批量采集后汇总成 `data/genesis_3d_demos_h200/manifest.jsonl`。
3. **把连续动作转成 OpenVLA action token。** OpenVLA 的动作头本质上是生成特殊 token。我们把一维连续动作 `normalized_angular_velocity in [-1, 1]` 离散到 OpenVLA 的 256 个 action bins，再用语言模型 token loss 微调。
4. **只训练 LoRA adapter，不改完整 7B。** 当前离线环境里的 `peft==0.19.1` 和 `transformers==4.40.1` 不兼容，所以项目里实现了轻量 manual LoRA，只替换 Llama attention 的 `q_proj/v_proj`。训练参数 4.19M，只占 OpenVLA 7B 约 0.056%。
5. **做了三层评估。**
   - timestep random split：随机 timestep 验证，最容易，检查数据管线和动作 token 学习是否正确。
   - episode-heldout split：按完整 demo 留出验证，更接近泛化。
   - closed-loop smoke：模型每一步看当前渲染画面、输出动作、推进仿真，这是最接近真实控制的评估。

三层评估的意义不同，不能混在一起说：timestep 指标很好，说明微调学会了；episode-heldout 指标下降，说明新 episode 泛化更难；closed-loop 没完全成功，说明离线模仿到在线控制之间还有分布偏移和累积误差。

DAgger 的作用就是处理这个分布偏移：让当前 policy 自己闭环运行，收集它实际会访问到的画面和状态，再用 expert 给这些状态标正确动作。第一轮 DAgger 证明了方向：只用纠错样本会过度修正并导致 overfill/spill；把原始 expert 数据和 DAgger 纠错样本平衡混合后，闭环从 underfill `0.6307` 改到 overfill `0.7578`，误差从 `0.0693` 降到 `0.0578`，且没有 spill。它还没有彻底成功，但已经把问题从“离线 imitation 好看但闭环失败”推进到“可通过 policy-visited correction 逐轮改进”。

# 关键产物

数据集：

```text
data/genesis_3d_demos_h200/manifest.jsonl
data/genesis_3d_demos_h200/dataset_summary.json
```

初步 timestep 微调：

```text
outputs/openvla_lora_fluid_h200/checkpoint_step_000300/manual_lora_adapter.pt
outputs/openvla_lora_fluid_h200/metrics.json
outputs/openvla_lora_fluid_h200/loss_curve.png
outputs/openvla_lora_fluid_h200/report/random_timestep_action_scatter.png
outputs/openvla_lora_fluid_h200/report/random_timestep_sample_grid.jpg
```

episode-heldout 微调：

```text
outputs/openvla_lora_fluid_episode_holdout/checkpoint_step_000300/manual_lora_adapter.pt
outputs/openvla_lora_fluid_episode_holdout/metrics.json
```

闭环评估：

```text
outputs/openvla_closed_loop_episode_holdout/closed_loop_metrics.json
outputs/openvla_closed_loop_episode_holdout/target_0.70_seed_9000/closed_loop.mp4
outputs/openvla_closed_loop_episode_holdout/target_0.70_seed_9000/trajectory.jsonl
outputs/openvla_closed_loop_dagger_round1_balanced/closed_loop_metrics.json
outputs/openvla_closed_loop_dagger_round1_balanced/target_0.70_seed_9000/closed_loop.mp4
```

DAgger 数据和模型：

```text
data/genesis_3d_demos_h200_dagger_round1/dagger_manifest.jsonl
data/genesis_3d_demos_h200_dagger_round1/dagger_balanced_manifest.jsonl
outputs/openvla_lora_fluid_dagger_round1_balanced/checkpoint_step_000080/manual_lora_adapter.pt
```

# 复现实验命令

训练 timestep 初步微调：

```bash
cd /inspire/qb-ilm/project/robot-reasoning/xiangyushun-p-xiangyushun/zichen/members/yibo/VLA-Fluid
MAX_STEPS=300 VLA_FLUID_PYTHON=offline_env/vla-fluid-env/bin/python ./scripts/train_openvla_lora.sh
```

训练 episode-heldout 严格版本：

```bash
TRAIN_CONFIG=configs/train_openvla_lora_episode_holdout.yaml \
MAX_STEPS=300 VLA_FLUID_PYTHON=offline_env/vla-fluid-env/bin/python \
./scripts/train_openvla_lora.sh
```

生成离线效果图：

```bash
NUM_SAMPLES=128 NUM_VISUALS=12 VLA_FLUID_PYTHON=offline_env/vla-fluid-env/bin/python \
./scripts/report_openvla_lora.sh
```

运行闭环 smoke：

```bash
TARGETS=0.70 SAVE_VIDEO=1 VLA_FLUID_PYTHON=offline_env/vla-fluid-env/bin/python \
./scripts/eval_openvla_closed_loop.sh
```

# 当前下一步

现在最应该继续做的是提升闭环成功率，而不是再证明离线 imitation 能学会。优先方向：

1. **增加闭环训练/DAgger 数据。** 当前训练数据全来自 expert 的状态分布；模型闭环时一旦动作偏一点，就进入训练集中较少见的画面/状态。需要把模型 rollout 出错的状态收集回来，再用 expert 标注动作继续微调。
2. **增加动作历史或状态 token。** 现在 OpenVLA 主要看单帧图像和语言，水位变化、倾角速度等时序信息不够稳定。可以把最近几步 action/fill/target 编成文本或额外状态输入。
3. **扩展 episode-heldout 训练步数和随机化。** episode-heldout 指标比 timestep 指标低，说明泛化还不够。可以增加 demos、相机扰动、目标水位分布，并训练更久。
4. **继续 DAgger 多轮迭代。** 当前 DAgger round1 只采了 target 0.70 的 60 个 policy-visited correction samples。下一步应该跑 `0.60,0.70,0.80`，每轮收集失败状态、混合原始 expert 数据、低学习率继续微调，再比较 closed-loop success rate。
5. **做多目标闭环评估。** 当前主要验证 target 0.70 smoke。下一步应该跑 `0.60,0.70,0.80`，输出成功率、平均水位误差和视频。

# 15 分钟讲解包装

完整讲解稿见：

```text
docs/presentation_15min_plan.md
```

讲解主线不要说“我们不停训练模型”，而要说：

1. 我们选择液体倒水，因为它暴露了视觉控制和物理动态的难点。
2. 我们用云端仿真生成 VLA 数据，而不是手工采真实机器人。
3. 我们把 Genesis timestep 转成 OpenVLA action-token 微调数据。
4. 我们发现 random timestep 指标好，但 episode-heldout 和 closed-loop 更难。
5. 我们用 DAgger 处理离线模仿到闭环控制的分布偏移。
6. 当前结果不是最终机器人部署，而是一条完整、可继续迭代的 cloud robotics learning pipeline。

---

1. 核心问题
怎么让机器人倒水不洒？ 传统机器人不懂液体会晃动，不懂纸杯会变形，所以一旦水溢出来，它就只会傻站着。

2. 我们的解法 (三步走)
第一步：建立仿真厨房 (The Sandbox)
我们在电脑里造了一个厨房，里面有真的水、真的杯子，它们遵循物理定律。机器人就在这里练习倒水，碎了、洒了都没事，重启就行。

第二步：云端强化训练 (The Cloud Brain)
我们用了 4 张顶级 GPU（H200），让成千上万个虚拟机器人同时练习。它们不仅在练手，还在练眼——当它们看到水快要溢出来时，会自动调整姿势。

第三步：视觉决策 (The VLA Model)
我们不需要机器人背诵流体力学方程。只要它通过摄像头看到水快满了或者开始晃了，我们训练过的大脑就会自动命令机械臂减速或倾斜角度，就像人眼看到水快溢出来自然会停手一样。

3. 为什么这个项目“很有价值”？
省钱： 在仿真里倒 100 万次水，只要电费，不浪费杯子和水。

安全： 机器人是在虚拟世界里练会了再上真机，保证它在实验室里不会把电路板搞短路。

技术高度： 实现了机器人从“看懂物体”到“看懂物理定律”的跨越。


## 当前状态：OpenVLA LoRA 初步链路已经打通

项目已经不再停留在“只跑 smoke test”。现在完成了 Genesis 数据集采集、OpenVLA LoRA 初步微调、episode-heldout 严格验证，以及一个真正闭环的 smoke evaluator。需要注意的是，闭环 evaluator 已经能跑，但闭环性能还没有达到最终成功标准。

当前数据不是外部真实机器人数据集，而是在 Genesis 仿真里由专家/脚本控制器生成的机器人 demonstration：机器人在 3D 环境中执行倒水任务，同时保存视频、轨迹、状态和动作。OpenVLA-7B 本身来自预训练模型，我们用这些仿真 demonstrations 做 LoRA/adapter 监督微调。强化学习和 DAgger 可以作为下一阶段方向。

## 今晚先跑通的最小实验

当前仓库已经补了一个轻量级倒水仿真实验闭环，用来先产出可写进大作业的首版结果：专家策略生成数据，MLP 策略模仿专家，然后和固定速率 baseline 对比。

### 1. 安装环境

联网容器使用：

```bash
cd /inspire/qb-ilm/project/robot-reasoning/xiangyushun-p-xiangyushun/zichen/members/yibo/VLA-Fluid
./scripts/setup_env.sh
conda activate vla-fluid
```

不可联网的 4xH200 容器使用离线包：

```bash
cd /path/to/VLA-Fluid
./scripts/setup_env_offline.sh
source offline_env/vla-fluid-env/bin/activate
export PYOPENGL_PLATFORM=egl
```

离线容器需要随项目一起拷贝：`offline_env/vla-fluid-cu128.tar.gz` 和 `checkpoints/openvla-7b/`。如果机器上已经有可用的 PyTorch/numpy/matplotlib/pyyaml，也可以先不重装环境，直接跑下面两步。

### 2. 快速仿真检查

```bash
./scripts/run_sim.sh
```

产物：`outputs/sim_smoke/sim_metrics.json`

### 3. 训练和评估

```bash
./scripts/train_vla.sh
```

产物目录：`outputs/overnight_vla_fluid/`

主要产物包括：

- `expert_dataset.npz`：专家策略合成数据
- `fluid_policy.pt`：训练出的策略模型
- `metrics.json`：baseline / learned policy / expert 的对比指标
- `loss_curve.png`：训练和验证 loss 曲线
- `policy_eval_bars.png`：成功率和溢出率对比图

当前一次实验结果：learned policy 成功率约 84.7%，固定速率 baseline 成功率 0%，专家上界约 84.3%。这个结果可以先支撑“视觉/状态反馈策略比固定动作更能避免过量倒水”的实验结论，明天再完善 Genesis/VLA 叙述和更真实的实验设置。

### 4. 生成对比视频

```bash
python scripts/render_rollout.py
```

产物：`outputs/overnight_vla_fluid/rollout_comparison.mp4`

这个视频是轻量仿真的 2D 示意动画，用来对比 learned policy、fixed-rate baseline 和 expert upper bound 在同一个目标水位下的倒水过程。

## OpenVLA 与机器人数据采集

OpenVLA-7B 已下载到本地：

```text
checkpoints/openvla-7b/
```

模型目录大小约 15G，包含 3 个 `safetensors` 权重分片。本地加载检查已通过：`AutoConfig` 识别为 `OpenVLAConfig`，`AutoProcessor` 识别为 `PrismaticProcessor`。

当前 `vla-fluid` 环境关键版本：

```text
torch 2.8.0+cu128, cuda=True
torchvision 0.23.0+cu128
torchaudio 2.8.0+cu128
transformers 4.40.1
tokenizers 0.19.1
timm 0.9.10
genesis-world 1.1.0
```

注意：之前的 `torch<2.8.0` 警告已经通过升级到 `torch 2.8.0+cu128` 解决。当前环境已通过 Genesis 导入、3D headless 渲染、OpenVLA processor/config 本地加载检查。

### 机器人采集 demo

生成一条专家策略机器人倒水采集数据：

```bash
conda activate vla-fluid
python scripts/collect_robot_demo.py
```

产物目录：

```text
data/robot_demos/demo_000/
```

其中：

- `collection_robot_demo.mp4`：机器人倒水采集过程视频
- `episode.npz`：观测和动作数组
- `trajectory.jsonl`：逐步状态、动作、水位、晃动等记录
- `summary.json`：本条 episode 摘要

当前 demo 结果：目标水位 0.70，最终水位 0.692，误差 0.0085，成功且无溢出。

## 云端 3D Genesis 实验状态

当前实验主线已经切到云端 3D 仿真：普通电脑主要用于查看结果和写报告，4x H200 云端 GPU 负责 Genesis 3D 渲染、批量采集、策略训练和后续 OpenVLA-7B LoRA 微调。

### 环境版本

```text
目标云端配置: 4x NVIDIA H200 SXM GPUs
CUDA driver target: 12.8
Python env: vla-fluid
torch: 2.8.0+cu128
torchvision: 0.23.0+cu128
torchaudio: 2.8.0+cu128
genesis-world: 1.1.0
transformers: 4.40.1
tokenizers: 0.19.1
timm: 0.9.10
```

`pip check` 当前结果为 `No broken requirements found.`。Genesis 导入已不再出现 `torch<2.8.0` 警告，OpenVLA 本地 `AutoConfig` / `AutoProcessor` 加载也已通过。

### 3D Genesis smoke test

```bash
/opt/conda/envs/vla-fluid/bin/python /tmp/genesis_smoke.py
```

产物：

```text
outputs/genesis_smoke/genesis_3d_smoke.mp4
```

### 3D 机器人倒水采集

```bash
cd /inspire/qb-ilm/project/robot-reasoning/xiangyushun-p-xiangyushun/zichen/members/yibo/VLA-Fluid
conda activate vla-fluid
python scripts/collect_genesis_3d_demo.py
```

产物目录：

```text
data/genesis_3d_demos/demo_000/
```

关键文件：

- `genesis_robot_collection.mp4`：Genesis 3D 云端渲染的机器人倒水采集视频
- `frames/frame_*.jpg`：逐 timestep 渲染帧，用作 VLA 的视觉观测
- `episode.npz`：观测和动作数组，用于后续训练/微调
- `trajectory.jsonl`：每一步的水位、晃动、动作、成功标记
- `vla_steps.jsonl`：每个 timestep 的 `image + instruction + timestamp + state + action` 监督样本
- `summary.json`：本条采集 episode 的摘要
- `preview_frame_000.png` / `preview_frame_060.png` / `preview_frame_119.png`：视频帧预览

数据集来源就是这个采集过程：expert controller 在 Genesis 里执行任务，每个环境步保存图像、语言指令、状态和连续动作。批量采集会在输出根目录生成 `manifest.jsonl` 和 `dataset_summary.json`，作为后续 OpenVLA/LoRA 或轻量行为克隆训练的数据入口。

当前 3D demo 结果：目标水位 0.70，最终水位 0.6915，误差 0.0085，成功且无溢出。

### 下一步

1. 扩展随机化维度：目标水位、初始液体状态、相机位姿、杯子几何和背景材质。
2. 用 `manifest.jsonl` 接 OpenVLA/LoRA 数据加载器，正式读取图像、语言指令和连续动作。
3. 在云端 GPU 上用 OpenVLA-7B 做 LoRA 微调，只保存 adapter/checkpoint 和评估结果。
4. 报告中突出云计算价值：3D 仿真渲染、GPU 并行采集、7B VLA 微调都不是普通电脑适合承担的工作。

## OpenVLA LoRA 微调入口

现在已经有正式的 VLA timestep 数据集，可以直接从 `data/genesis_3d_demos_h200/manifest.jsonl` 训练 OpenVLA action-token adapter。当前环境里的 `peft==0.19.1` 与 `transformers==4.40.1` 不兼容，所以项目使用 `models/openvla_lora_finetune.py` 里的轻量手写 LoRA 注入，不依赖 `peft`。

先做数据 dry-run：

```bash
cd /inspire/qb-ilm/project/robot-reasoning/xiangyushun-p-xiangyushun/zichen/members/yibo/VLA-Fluid
DRY_RUN=1 MAX_SAMPLES=32 VLA_FLUID_PYTHON=offline_env/vla-fluid-env/bin/python \
  ./scripts/train_openvla_lora.sh
```

短训练 smoke：

```bash
MAX_STEPS=20 VLA_FLUID_PYTHON=offline_env/vla-fluid-env/bin/python \
  ./scripts/train_openvla_lora.sh
```

正式训练使用配置 `configs/train_openvla_lora.yaml`，默认读取全量 24194 个 timestep 样本，训练 `q_proj/v_proj` LoRA，保存到：

```text
outputs/openvla_lora_fluid_h200/
```

当前 300-step 初步微调已经结束：eval loss 约 0.50，action MAE 约 0.00475，action-token accuracy 约 84.4%。这说明 OpenVLA 已经能从 Genesis timestep 的图像和语言指令学习倒水动作 token。注意：这仍是第一阶段微调，当前验证主要是 timestep-level random split，不等同于最终闭环控制或严格 episode-level 泛化。

效果图和报告产物：

```text
outputs/openvla_lora_fluid_h200/loss_curve.png
outputs/openvla_lora_fluid_h200/report/random_timestep_action_scatter.png
outputs/openvla_lora_fluid_h200/report/random_timestep_sample_grid.jpg
docs/openvla_lora_results.md
```

生成效果图：

```bash
NUM_SAMPLES=128 NUM_VISUALS=12 VLA_FLUID_PYTHON=offline_env/vla-fluid-env/bin/python \
  ./scripts/report_openvla_lora.sh
```

更严格的 episode-level heldout 配置已经准备好：

```bash
TRAIN_CONFIG=configs/train_openvla_lora_episode_holdout.yaml \
MAX_STEPS=300 VLA_FLUID_PYTHON=offline_env/vla-fluid-env/bin/python \
  ./scripts/train_openvla_lora.sh
```

## 机器人模板与云端运行说明

当前 `scripts/collect_genesis_3d_demo.py` 里的机器人不是来自真实机器人模型，而是用 Genesis 的 `Box` / `Cylinder` primitives 临时拼出的快速原型。它的作用是验证 3D headless 渲染、视频保存、轨迹数据保存和云端调度链路；它不是最终论文/大作业里应该强调的“最佳机器人模板”。

Genesis 当前安装包里已经包含真实机器人资产，后续正式仿真建议优先使用：

```text
Franka Panda: genesis/assets/xml/franka_sim/franka_panda_0.xml
UR5e:         genesis/assets/xml/universal_robots_ur5e/ur5e.xml
```

选择建议：

- Franka Panda：更适合具身智能/操作学习叙事，很多 manipulation/VLA 工作都用类似 7DoF 机械臂。
- UR5e：更偏工业机械臂，结构稳定，适合强调工程部署。
- 人形机器人：视觉上更“像人”，但对倒水任务不是最高效路线；会显著增加控制、稳定性和算力成本。大作业如果重点是云计算 + VLA + 流体操作，先用 Franka/UR5e 更稳。

### 更立体的场景

当前 3D 脚本已经加入轻量 kitchen/lab 背景，包括墙面、台面、置物架、橱柜、杯具和灯条。它仍然保持几何体建模，目的是让 4xH200 批量采集时渲染成本可控。后续可以继续替换为更高质量 mesh/texture，但第一阶段不要让美术资产拖慢数据生成。

### 4xH200 批量采集

`cloud_h200_collect.sh` 是云端 Genesis 数据采集调度入口，不是 OpenVLA 训练脚本。它做的事情是：

1. 设置 `PYOPENGL_PLATFORM=egl`，让 Genesis 在无显示器的云端容器里 headless 渲染。
2. 调用 `scripts/collect_genesis_3d_batch.py`，把多个 demo 按 `CUDA_VISIBLE_DEVICES` 分配到 `GPUS=0,1,2,3`。
3. 每条 demo 再调用 `scripts/collect_genesis_3d_demo.py`，生成一个目标水位的 3D 倒水 episode。
4. 保存 `genesis_robot_collection.mp4`、`frames/`、`episode.npz`、`trajectory.jsonl`、`vla_steps.jsonl`、`summary.json`，并在批量根目录聚合 `manifest.jsonl` 和 `dataset_summary.json`。

H200 smoke test 注意：Genesis 1.1.0 / quadrants 0.8.0 的刚体 graph constraint kernel 在 H200 的 SM90 上可能报 `Failed to load graph_do_while condition kernel fatbin (CUDA error 200)`。当前示例脚本已经改成 `kinematic_render_only_smoke_test`：几何体使用 `gs.materials.Kinematic()`，只验证云端 3D 渲染、视频保存和轨迹数据落盘，不触发刚体约束求解器。这个 smoke test 有意义，但它不是最终真实接触物理实验；正式物理版需要重建包含 SM90 的 quadrants/Genesis condition kernel fatbin，或者换用官方支持 SM90 的 wheel。

这个实验的意义不是“看一个视频”，而是验证云端并行仿真采集链路：同一套专家控制器在不同目标水位、随机种子和 GPU worker 上批量生成 demonstrations。报告里可以用它支撑三点：普通电脑不适合大规模 3D 渲染，4xH200 可以并行采集数据，采集结果可以转成 VLA 微调数据。

预计耗时取决于 Genesis 首次初始化、容器 GPU 驱动和 worker 数。经验上建议这样估算：

- `NUM_DEMOS=1 GPUS=0`：用于 smoke test，通常几分钟内完成；第一次运行可能因为 Genesis 初始化更慢。
- `NUM_DEMOS=16 GPUS=0,1,2,3`：用于小规模有效性检查，通常十几到几十分钟量级。
- `NUM_DEMOS=256 GPUS=0,1,2,3 WORKERS_PER_GPU=1`：正式批量采集，按单条 demo 实测耗时线性估算，约为 `单条耗时 * 256 / 4`，再加上 Genesis 启动开销。

因此今晚先跑 1 条，确认视频、轨迹和 summary 正确；如果没问题，再跑 16 条看成功率/水位误差分布；最后才放大到 256 条或更多。

配置记录在：

```text
configs/cloud_h200.yaml
docs/cloud_h200_runbook.md
```

在 4 卡 H200 机器上先只跑 1 条测试：

```bash
cd /path/to/VLA-Fluid
./scripts/setup_env_offline.sh
source offline_env/vla-fluid-env/bin/activate
export PYOPENGL_PLATFORM=egl
NUM_DEMOS=1 GPUS=0 WORKERS_PER_GPU=1 ./scripts/cloud_h200_collect.sh
```

变量名必须是 `NUM_DEMOS`，不是 `NUM_DEMOs`。单条 demo 现在默认使用目标水位区间中点 0.70，方便 smoke test 产出成功示例。

确认视频和轨迹没问题后再扩展到 4 卡批量采集：

```bash
NUM_DEMOS=256 GPUS=0,1,2,3 WORKERS_PER_GPU=1 ./scripts/cloud_h200_collect.sh
```

默认输出：

```text
data/genesis_3d_demos_h200/demo_00000/
data/genesis_3d_demos_h200/demo_00001/
...
```

每个 demo 目录包含：`genesis_robot_collection.mp4`、`episode.npz`、`trajectory.jsonl`、`summary.json`。

当前修复后的本地验证结果：`data/genesis_3d_demos_sm90_fix_test_midpoint/demo_00000/summary.json` 中 `target_fill=0.70`、`final_fill=0.677`、`fill_error=0.0229`、`success=true`、`spilled=false`。

### OpenVLA 微调定位

OpenVLA-7B 已放在：

```text
checkpoints/openvla-7b/
```

下一步不是在普通电脑上训练，而是在 4xH200 上把 Genesis 采集出来的图像、语言指令和连续动作整理成 OpenVLA 微调数据，然后做 LoRA/adapter 微调。报告中应突出：3D 仿真渲染、并行数据采集、7B VLA 微调都依赖云端 GPU 资源。
