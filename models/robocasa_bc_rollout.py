from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw
import torch

ROOT = Path(__file__).resolve().parents[1]
ZICHEN_ROOT = ROOT.parents[2]
GIFT_WAM_ROOT = ZICHEN_ROOT / 'CoRL2026' / 'GIFT-WAM'
for path in [GIFT_WAM_ROOT / 'src', GIFT_WAM_ROOT / 'scripts', ZICHEN_ROOT / 'sim' / 'robocasa', ZICHEN_ROOT / 'sim' / 'robosuite']:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from giftwam.data_collection.robocasa_source import RoboCasaLeRobotSource  # noqa: E402
import collect_robocasa_rollout_views as rollout  # noqa: E402
from models.robocasa_bc_train import BCPolicy  # noqa: E402

ACTION_KEY_ORDERING_HDF5 = {
    'end_effector_position': (0, 3),
    'end_effector_rotation': (3, 6),
    'gripper_close': (6, 7),
    'base_motion': (7, 11),
    'control_mode': (11, 12),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Render before/after RoboCasa BC policy rollout videos.')
    parser.add_argument('--checkpoint', default='outputs/robocasa_stage2/bc_pickplace_cab2counter/bc_policy.pt')
    parser.add_argument('--source-root', default=str(ZICHEN_ROOT / 'sim/robocasa/datasets/v1.0/pretrain/atomic/PickPlaceCabinetToCounter/20250819/lerobot'))
    parser.add_argument('--output-dir', default='outputs/robocasa_stage2/bc_pickplace_cab2counter_rollout')
    parser.add_argument('--episode', type=int, default=105)
    parser.add_argument('--max-steps', type=int, default=160)
    parser.add_argument('--height', type=int, default=256)
    parser.add_argument('--width', type=int, default=256)
    parser.add_argument('--fps', type=int, default=20)
    parser.add_argument('--camera', default='robot0_agentview_left')
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--device', default='cuda:0')
    return parser.parse_args()


def load_model(path: Path, device: torch.device) -> tuple[BCPolicy, dict[str, Any]]:
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    model = BCPolicy(
        int(ckpt['state_dim']),
        int(ckpt['action_dim']),
        int(ckpt['config'].get('hidden_dim', 256)),
        int(ckpt['config'].get('num_layers', 3)),
        float(ckpt['config'].get('dropout', 0.05)),
    )
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device).eval()
    return model, ckpt


def make_random_model(ckpt: dict[str, Any], device: torch.device, seed: int) -> BCPolicy:
    torch.manual_seed(int(seed))
    model = BCPolicy(
        int(ckpt['state_dim']),
        int(ckpt['action_dim']),
        int(ckpt['config'].get('hidden_dim', 256)),
        int(ckpt['config'].get('num_layers', 3)),
        float(ckpt['config'].get('dropout', 0.05)),
    )
    model.to(device).eval()
    return model


def predict_lerobot_action(model: BCPolicy, state: np.ndarray, ckpt: dict[str, Any], device: torch.device) -> np.ndarray:
    x = (state.astype(np.float32) - ckpt['x_mean']) / ckpt['x_std']
    with torch.no_grad():
        pred_norm = model(torch.from_numpy(x[None]).to(device)).cpu().numpy()[0]
    action = pred_norm * ckpt['y_std'] + ckpt['y_mean']
    return np.clip(action.astype(np.float32), -1.0, 1.0)


def reorder_lerobot_action(action_lerobot: np.ndarray, modality: dict[str, Any]) -> np.ndarray:
    action = np.asarray(action_lerobot, dtype=np.float32).reshape(1, -1)
    out = np.zeros_like(action)
    for key, info in sorted(modality['action'].items(), key=lambda kv: kv[1]['start']):
        lerobot_start = int(info['start'])
        lerobot_end = int(info['end'])
        hdf5_start, hdf5_end = ACTION_KEY_ORDERING_HDF5[key]
        out[:, hdf5_start:hdf5_end] = action[:, lerobot_start:lerobot_end]
    return out[0]


def render_policy(name: str, model: BCPolicy, ckpt: dict[str, Any], env, robosuite_module, source: RoboCasaLeRobotSource, episode, args: argparse.Namespace, out_dir: Path, device: torch.device) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    video_path = out_dir / f'{name}.mp4'
    writer = imageio.get_writer(video_path, fps=int(args.fps), codec='libx264', pixelformat='yuv420p', quality=8)
    expert_lerobot = np.stack(episode.table['action'].to_list()).astype(np.float32)
    obs_states = np.stack(episode.table['observation.state'].to_list()).astype(np.float32)
    steps = min(int(args.max_steps), len(obs_states), len(expert_lerobot))
    errors = []
    action_mae = []
    success_trace = []
    start = time.perf_counter()
    try:
        rollout.reset_episode(env, robosuite_module, episode)
        for t in range(steps):
            lerobot_action = predict_lerobot_action(model, obs_states[t], ckpt, device)
            action_mae.append(float(np.mean(np.abs(lerobot_action - expert_lerobot[t]))))
            env_action = reorder_lerobot_action(lerobot_action, source.modality)
            env.step(env_action)
            rollout.update_env_state(env)
            if t < len(episode.states) - 1:
                sim_state = np.asarray(env.sim.get_state().flatten())
                errors.append(float(np.linalg.norm(episode.states[t + 1] - sim_state)))
            try:
                success_trace.append(bool(env._check_success()))
            except Exception:
                pass
            frame = rollout.render_camera(env, args.camera, height=args.height, width=args.width)
            writer.append_data(frame)
    finally:
        writer.close()
    summary = {
        'name': name,
        'video': str(video_path),
        'steps': int(steps),
        'camera': args.camera,
        'conditioning': 'recorded observation.state[t]; action drives RoboCasa env.step',
        'mean_action_mae_vs_expert': float(np.mean(action_mae)) if action_mae else None,
        'final_state_l2_vs_replay': float(errors[-1]) if errors else None,
        'mean_state_l2_vs_replay': float(np.mean(errors)) if errors else None,
        'success_any': bool(any(success_trace)) if success_trace else None,
        'success_final': bool(success_trace[-1]) if success_trace else None,
        'elapsed_sec': float(time.perf_counter() - start),
    }
    (out_dir / f'{name}_summary.json').write_text(json.dumps(summary, indent=2, sort_keys=True), encoding='utf-8')
    return summary


def ensure_rgb(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        frame = np.stack([frame] * 3, axis=-1)
    if frame.shape[-1] == 4:
        frame = frame[..., :3]
    return frame.astype(np.uint8)


def draw_label(frame: np.ndarray, label: str, summary: dict[str, Any]) -> np.ndarray:
    img = Image.fromarray(ensure_rgb(frame)).convert('RGB')
    draw = ImageDraw.Draw(img)
    lines = [
        label,
        f"action MAE={summary.get('mean_action_mae_vs_expert'):.4f}",
        f"state L2={summary.get('final_state_l2_vs_replay'):.2f} success={summary.get('success_final')}",
    ]
    x, y = 8, 8
    for line in lines:
        bbox = draw.textbbox((x, y), line)
        draw.rectangle((bbox[0] - 4, bbox[1] - 3, bbox[2] + 4, bbox[3] + 3), fill=(255, 255, 255))
        draw.text((x, y), line, fill=(0, 0, 0))
        y += 18
    return np.asarray(img)


def make_comparison(before: dict[str, Any], after: dict[str, Any], out_dir: Path, fps: int) -> dict[str, str]:
    left_reader = imageio.get_reader(before['video'])
    right_reader = imageio.get_reader(after['video'])
    frames = []
    try:
        n = min(left_reader.count_frames(), right_reader.count_frames())
        for i in range(n):
            lf = draw_label(left_reader.get_data(i), 'Before: random policy', before)
            rf = draw_label(right_reader.get_data(i), 'After: BC policy', after)
            h = min(lf.shape[0], rf.shape[0])
            lf = np.asarray(Image.fromarray(lf).resize((int(lf.shape[1] * h / lf.shape[0]), h)))
            rf = np.asarray(Image.fromarray(rf).resize((int(rf.shape[1] * h / rf.shape[0]), h)))
            gap = np.full((h, 8, 3), 245, dtype=np.uint8)
            frames.append(np.concatenate([lf, gap, rf], axis=1))
    finally:
        left_reader.close()
        right_reader.close()
    comparison = out_dir / 'before_after_comparison.mp4'
    keyframes = out_dir / 'before_after_keyframes.jpg'
    imageio.mimsave(comparison, frames, fps=int(fps), quality=8, macro_block_size=1)
    picks = [0, len(frames) // 2, len(frames) - 1]
    Image.fromarray(np.concatenate([frames[i] for i in picks], axis=0)).save(keyframes, quality=92)
    return {'comparison_video': str(comparison), 'keyframes': str(keyframes)}


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith('cuda') else 'cpu')
    out_dir = ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    trained, ckpt = load_model(ROOT / args.checkpoint, device)
    random_model = make_random_model(ckpt, device, args.seed)
    source = RoboCasaLeRobotSource(Path(args.source_root))
    episode = source.load_episode(args.episode)
    env = None
    try:
        dummy = argparse.Namespace(robocasa_root=str(ZICHEN_ROOT / 'sim/robocasa'), seed=args.seed)
        env, robosuite_module = rollout.create_env(source, dummy)
        before = render_policy('before_random', random_model, ckpt, env, robosuite_module, source, episode, args, out_dir, device)
        after = render_policy('after_bc', trained, ckpt, env, robosuite_module, source, episode, args, out_dir, device)
    finally:
        if env is not None:
            env.close()
    artifacts = make_comparison(before, after, out_dir, args.fps)
    summary = {'before': before, 'after': after, 'artifacts': artifacts, 'episode': int(args.episode), 'task': 'PickPlaceCabinetToCounter'}
    (out_dir / 'rollout_comparison_summary.json').write_text(json.dumps(summary, indent=2, sort_keys=True), encoding='utf-8')
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
