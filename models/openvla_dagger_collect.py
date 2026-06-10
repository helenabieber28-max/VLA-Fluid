from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image
from transformers import AutoConfig, AutoProcessor
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.fluid_kitchen import FluidKitchenConfig, FluidKitchenSim
from models.openvla_closed_loop_eval import current_info, get_dtype, load_model, predict_action
from models.openvla_lora_finetune import ActionTokenizer, LoraRunConfig, load_yaml, set_seed
from scripts.collect_genesis_3d_demo import create_scene, update_scene
from utils.logger import ensure_dir, write_json

DEFAULT_INSTRUCTION = 'Pour water into the target cup to the red target line without spilling.'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Collect DAgger correction samples from OpenVLA closed-loop states.')
    parser.add_argument('--config', default='configs/train_openvla_lora_episode_holdout.yaml')
    parser.add_argument('--checkpoint', default='outputs/openvla_lora_fluid_episode_holdout/checkpoint_step_000300/manual_lora_adapter.pt')
    parser.add_argument('--base-dataset-root', default='data/genesis_3d_demos_h200')
    parser.add_argument('--output-root', default='data/genesis_3d_demos_h200_dagger_round1')
    parser.add_argument('--targets', default='0.60,0.70,0.80')
    parser.add_argument('--seed', type=int, default=12000)
    parser.add_argument('--max-steps', type=int, default=80)
    parser.add_argument('--instruction', default=DEFAULT_INSTRUCTION)
    parser.add_argument('--save-policy-video', action='store_true')
    return parser.parse_args()


def load_env_config() -> FluidKitchenConfig:
    with (ROOT / 'configs/env_fluid.yaml').open('r', encoding='utf-8') as f:
        return FluidKitchenConfig.from_dict(yaml.safe_load(f) or {})


def copy_base_manifest(base_root: Path, output_root: Path) -> int:
    source = base_root / 'manifest.jsonl'
    dest = output_root / 'manifest.jsonl'
    count = 0
    with source.open('r', encoding='utf-8') as src, dest.open('w', encoding='utf-8') as dst:
        for line in src:
            row = json.loads(line)
            row['image'] = str((Path('..') / base_root.name / row['image']).as_posix())
            row['source'] = 'expert_original'
            dst.write(json.dumps(row, sort_keys=True) + '\n')
            count += 1
    return count


def append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(row, sort_keys=True) + '\n')


def collect_one(
    model,
    processor,
    action_tokenizer: ActionTokenizer,
    env_cfg: FluidKitchenConfig,
    output_root: Path,
    target: float,
    seed: int,
    instruction: str,
    dtype: torch.dtype,
    device: torch.device,
    max_steps: int,
    save_policy_video: bool,
) -> Dict[str, Any]:
    env = FluidKitchenSim(env_cfg, seed=seed)
    obs = env.reset(target_fill=target)
    scene, cam, cup, robot, stream = create_scene()
    demo_id = f'dagger_target_{target:.2f}_seed_{seed}'
    demo_dir = ensure_dir(output_root / demo_id)
    frames_dir = ensure_dir(demo_dir / 'frames')
    policy_rows: List[Dict[str, Any]] = []
    video_frames: List[np.ndarray] = []
    done = False
    step = 0
    while not done and step < max_steps:
        info_before = current_info(env)
        expert_action = float(env.expert_action())
        update_scene(cup, robot, stream, info_before, step)
        scene.step()
        rgb, *_ = cam.render(rgb=True, depth=False, segmentation=False, normal=False)
        rel_image = Path(demo_id) / 'frames' / f'frame_{step:06d}.jpg'
        imageio.imwrite(output_root / rel_image, rgb, quality=90)
        policy_action, policy_token = predict_action(
            model, processor, action_tokenizer, Image.fromarray(rgb).convert('RGB'), instruction, dtype, device
        )
        obs_before = obs.copy()
        obs, _, done, info_after = env.step(policy_action)
        row = {
            'action': {'normalized_angular_velocity': expert_action},
            'policy_action': {'normalized_angular_velocity': float(policy_action), 'action_token': int(policy_token)},
            'action_format': 'DAgger expert correction for current policy-visited state; normalized source-cup angular velocity in [-1, 1]',
            'demo_id': demo_id,
            'dt': float(env_cfg.dt),
            'episode_dir': demo_id,
            'image': rel_image.as_posix(),
            'instruction': instruction,
            'observation': obs_before.astype(float).tolist(),
            'source': 'dagger_policy_state_expert_label',
            'state': {
                'fill': float(info_before['fill']),
                'target_fill': float(info_before['target_fill']),
                'fill_error': float(info_before['fill_error']),
                'slosh': float(info_before['slosh']),
                'deformation': float(info_before['deformation']),
                'angle_rad': float(info_before['angle']),
                'spilled': bool(info_before['spilled']),
                'success': bool(info_before['success']),
            },
            'step': step,
            'timestamp_s': float(step * env_cfg.dt),
        }
        append_jsonl(output_root / 'manifest.jsonl', row)
        policy_rows.append({
            **dict(info_after),
            'step': step,
            'expert_action': expert_action,
            'policy_action': float(policy_action),
            'target_fill': float(env.target_fill),
        })
        if save_policy_video:
            video_frames.append(rgb)
        step += 1
    final = policy_rows[-1]
    summary = {
        'demo_id': demo_id,
        'seed': seed,
        'target_fill': float(target),
        'steps': len(policy_rows),
        'final_fill': float(final['fill']),
        'fill_error': float(final['fill_error']),
        'success': bool(final['success']),
        'spilled': bool(final['spilled']),
        'mean_abs_policy_minus_expert': float(np.mean([abs(r['policy_action'] - r['expert_action']) for r in policy_rows])),
    }
    with (demo_dir / 'policy_trajectory.jsonl').open('w', encoding='utf-8') as f:
        for row in policy_rows:
            f.write(json.dumps(row, sort_keys=True) + '\n')
    write_json(demo_dir / 'summary.json', summary)
    if save_policy_video and video_frames:
        imageio.mimsave(demo_dir / 'policy_rollout.mp4', video_frames, fps=12, quality=8)
    return summary


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    cfg = LoraRunConfig(**{**LoraRunConfig().__dict__, **load_yaml(ROOT / args.config)})
    dtype = get_dtype(cfg.torch_dtype)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    output_root = ensure_dir(ROOT / args.output_root)
    base_root = ROOT / args.base_dataset_root
    original_count = copy_base_manifest(base_root, output_root)
    hf_config = AutoConfig.from_pretrained(ROOT / cfg.model_path, trust_remote_code=True, local_files_only=True)
    processor = AutoProcessor.from_pretrained(ROOT / cfg.model_path, trust_remote_code=True, local_files_only=True)
    action_tokenizer = ActionTokenizer(hf_config)
    model = load_model(ROOT, cfg, ROOT / args.checkpoint, dtype, device)
    env_cfg = load_env_config()
    targets = [float(x) for x in args.targets.split(',') if x.strip()]
    summaries = []
    for i, target in enumerate(targets):
        summaries.append(collect_one(
            model=model,
            processor=processor,
            action_tokenizer=action_tokenizer,
            env_cfg=env_cfg,
            output_root=output_root,
            target=target,
            seed=args.seed + i,
            instruction=args.instruction,
            dtype=dtype,
            device=device,
            max_steps=args.max_steps,
            save_policy_video=args.save_policy_video,
        ))
    dagger_count = int(sum(s['steps'] for s in summaries))
    summary = {
        'base_dataset_root': str(base_root),
        'output_root': str(output_root),
        'manifest': 'manifest.jsonl',
        'original_samples': original_count,
        'dagger_samples': dagger_count,
        'total_samples': original_count + dagger_count,
        'policy_checkpoint': str(ROOT / args.checkpoint),
        'targets': targets,
        'episodes': summaries,
    }
    write_json(output_root / 'dataset_summary.json', summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f'DAgger dataset written to: {output_root}')


if __name__ == '__main__':
    main()
