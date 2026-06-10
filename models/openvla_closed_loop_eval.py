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
from PIL import Image, ImageDraw
from transformers import AutoConfig, AutoModelForVision2Seq, AutoProcessor
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.fluid_kitchen import FluidKitchenConfig, FluidKitchenSim
from models.openvla_lora_finetune import ActionTokenizer, LoraRunConfig, inject_lora, load_yaml, set_seed
from scripts.collect_genesis_3d_demo import create_scene, update_scene
from utils.logger import ensure_dir, write_json

DEFAULT_INSTRUCTION = 'Pour water into the target cup to the red target line without spilling.'
DEFAULT_EMPTY_TOKEN_ID = 29871


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Closed-loop OpenVLA LoRA evaluation in FluidKitchenSim with Genesis rendered observations.')
    parser.add_argument('--config', default='configs/train_openvla_lora_episode_holdout.yaml')
    parser.add_argument('--checkpoint', default='outputs/openvla_lora_fluid_episode_holdout/checkpoint_step_000300/manual_lora_adapter.pt')
    parser.add_argument('--output-dir', default='outputs/openvla_closed_loop_episode_holdout')
    parser.add_argument('--targets', default='0.60,0.70,0.80')
    parser.add_argument('--seed', type=int, default=9000)
    parser.add_argument('--fps', type=int, default=12)
    parser.add_argument('--max-steps', type=int, default=None)
    parser.add_argument('--instruction', default=DEFAULT_INSTRUCTION)
    parser.add_argument('--save-video', action='store_true')
    return parser.parse_args()


def get_dtype(name: str) -> torch.dtype:
    if name == 'bfloat16':
        return torch.bfloat16
    if name == 'float16':
        return torch.float16
    return torch.float32


def load_env_config() -> FluidKitchenConfig:
    with (ROOT / 'configs/env_fluid.yaml').open('r', encoding='utf-8') as f:
        return FluidKitchenConfig.from_dict(yaml.safe_load(f) or {})


def current_info(env: FluidKitchenSim) -> Dict[str, float]:
    fill_error = abs(env.target_fill - env.fill)
    success = (not env.spilled) and fill_error <= env.config.success_tolerance
    return {
        'fill': float(env.fill),
        'target_fill': float(env.target_fill),
        'fill_error': float(fill_error),
        'slosh': float(env.slosh),
        'deformation': float(env.deformation),
        'angle': float(env.angle),
        'spilled': float(env.spilled),
        'success': float(success),
    }


def load_model(root: Path, cfg: LoraRunConfig, checkpoint: Path, dtype: torch.dtype, device: torch.device):
    model = AutoModelForVision2Seq.from_pretrained(
        root / cfg.model_path,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        local_files_only=True,
    )
    for param in model.parameters():
        param.requires_grad = False
    inject_lora(model, cfg.lora_targets, cfg.lora_rank, cfg.lora_alpha, 0.0)
    state = torch.load(checkpoint, map_location='cpu')
    model.load_state_dict(state, strict=False)
    model = model.to(device=device, dtype=dtype)
    model.eval()
    return model


def predict_action(model, processor, action_tokenizer: ActionTokenizer, image: Image.Image, instruction: str, dtype: torch.dtype, device: torch.device) -> tuple[float, int]:
    prompt = f'In: What action should the robot take to {instruction}?\nOut:'
    ids = processor.tokenizer(prompt, add_special_tokens=True, truncation=True, max_length=126).input_ids
    if ids[-1] != DEFAULT_EMPTY_TOKEN_ID:
        ids.append(DEFAULT_EMPTY_TOKEN_ID)
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids, device=device)
    pixel_values = processor.image_processor([image.convert('RGB')], return_tensors='pt')['pixel_values'].to(device=device, dtype=dtype)
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, pixel_values=pixel_values, use_cache=False)
    valid_token_ids = torch.tensor(action_tokenizer.action_token_ids, device=device, dtype=torch.long)
    patch_offset = outputs.logits.shape[1] - input_ids.shape[1]
    pos = input_ids.shape[1] + patch_offset - 1
    action_logits = outputs.logits[0, pos].index_select(dim=0, index=valid_token_ids)
    token_id = int(valid_token_ids[int(torch.argmax(action_logits).item())].item())
    return action_tokenizer.token_to_action(token_id), token_id


def overlay_frame(rgb: np.ndarray, row: Dict[str, Any]) -> np.ndarray:
    img = Image.fromarray(rgb).convert('RGB')
    draw = ImageDraw.Draw(img)
    lines = [
        f"target={row['target_fill']:.2f} fill={row['fill']:.3f} err={row['fill_error']:.3f}",
        f"action={row['action']:+.3f} slosh={row['slosh']:.3f} step={row['step']}",
    ]
    x, y = 12, 12
    for line in lines:
        bbox = draw.textbbox((x, y), line)
        draw.rectangle((bbox[0] - 4, bbox[1] - 3, bbox[2] + 4, bbox[3] + 3), fill=(255, 255, 255))
        draw.text((x, y), line, fill=(0, 0, 0))
        y += 20
    return np.asarray(img)


def rollout_one(model, processor, action_tokenizer, env_cfg: FluidKitchenConfig, target: float, seed: int, output_dir: Path, fps: int, save_video: bool, dtype: torch.dtype, device: torch.device, instruction: str, max_steps: int | None) -> Dict[str, Any]:
    env = FluidKitchenSim(env_cfg, seed=seed)
    obs = env.reset(target_fill=target)
    scene, cam, cup, robot, stream = create_scene()
    rows: List[Dict[str, Any]] = []
    frames: List[np.ndarray] = []
    done = False
    step = 0
    while not done:
        info_before = current_info(env)
        update_scene(cup, robot, stream, info_before, step)
        scene.step()
        rgb, *_ = cam.render(rgb=True, depth=False, segmentation=False, normal=False)
        image = Image.fromarray(rgb).convert('RGB')
        action, token_id = predict_action(model, processor, action_tokenizer, image, instruction, dtype, device)
        obs, _, done, info_after = env.step(action)
        row = dict(info_after)
        row.update({
            'step': step,
            'action': float(action),
            'action_token': int(token_id),
            'target_fill': float(env.target_fill),
        })
        rows.append(row)
        if save_video:
            frames.append(overlay_frame(rgb, row))
        step += 1
        if max_steps is not None and step >= max_steps:
            break
    final = rows[-1]
    summary = {
        'seed': seed,
        'target_fill': float(target),
        'steps': len(rows),
        'final_fill': float(final['fill']),
        'fill_error': float(final['fill_error']),
        'peak_slosh': float(max(r['slosh'] for r in rows)),
        'success': bool(final['success']),
        'spilled': bool(final['spilled']),
        'mean_abs_action': float(np.mean([abs(r['action']) for r in rows])),
    }
    episode_dir = ensure_dir(output_dir / f'target_{target:.2f}_seed_{seed}')
    with (episode_dir / 'trajectory.jsonl').open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + '\n')
    write_json(episode_dir / 'summary.json', summary)
    if save_video and frames:
        imageio.mimsave(episode_dir / 'closed_loop.mp4', frames, fps=fps, quality=8)
    return summary


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    cfg = LoraRunConfig(**{**LoraRunConfig().__dict__, **load_yaml(ROOT / args.config)})
    dtype = get_dtype(cfg.torch_dtype)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    hf_config = AutoConfig.from_pretrained(ROOT / cfg.model_path, trust_remote_code=True, local_files_only=True)
    processor = AutoProcessor.from_pretrained(ROOT / cfg.model_path, trust_remote_code=True, local_files_only=True)
    action_tokenizer = ActionTokenizer(hf_config)
    model = load_model(ROOT, cfg, ROOT / args.checkpoint, dtype, device)
    env_cfg = load_env_config()
    output_dir = ensure_dir(ROOT / args.output_dir)
    targets = [float(x) for x in args.targets.split(',') if x.strip()]
    summaries = []
    for i, target in enumerate(targets):
        summaries.append(rollout_one(
            model=model,
            processor=processor,
            action_tokenizer=action_tokenizer,
            env_cfg=env_cfg,
            target=target,
            seed=args.seed + i,
            output_dir=output_dir,
            fps=args.fps,
            save_video=args.save_video,
            dtype=dtype,
            device=device,
            instruction=args.instruction,
            max_steps=args.max_steps,
        ))
    aggregate = {
        'checkpoint': str(ROOT / args.checkpoint),
        'config': args.config,
        'num_episodes': len(summaries),
        'success_rate': float(np.mean([s['success'] for s in summaries])),
        'spill_rate': float(np.mean([s['spilled'] for s in summaries])),
        'mean_fill_error': float(np.mean([s['fill_error'] for s in summaries])),
        'mean_peak_slosh': float(np.mean([s['peak_slosh'] for s in summaries])),
        'episodes': summaries,
    }
    write_json(output_dir / 'closed_loop_metrics.json', aggregate)
    print(json.dumps(aggregate, indent=2, sort_keys=True))
    print(f'Closed-loop artifacts written to: {output_dir}')


if __name__ == '__main__':
    main()
