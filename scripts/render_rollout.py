from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Polygon, Rectangle
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.fluid_kitchen import FluidKitchenConfig, FluidKitchenSim
from models.openvla_tuner import FluidPolicyNet
from utils.logger import ensure_dir, write_json


def load_yaml(path: Path) -> Dict:
    with path.open('r', encoding='utf-8') as f:
        return yaml.safe_load(f) or {}


def load_model(root: Path, output_dir: Path, obs_dim: int, train_cfg: Dict) -> FluidPolicyNet:
    ckpt_path = output_dir / 'fluid_policy.pt'
    checkpoint = torch.load(ckpt_path, map_location='cpu')
    cfg = checkpoint.get('train_cfg', train_cfg)
    model = FluidPolicyNet(obs_dim, int(cfg['hidden_dim']), int(cfg['num_layers']))
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model


def collect_rollout(env_cfg: FluidKitchenConfig, policy_name: str, model: FluidPolicyNet | None, seed: int, target_fill: float) -> List[Dict[str, float]]:
    env = FluidKitchenSim(env_cfg, seed=seed)
    obs = env.reset(target_fill=target_fill)
    frames: List[Dict[str, float]] = []
    done = False
    while not done:
        if policy_name == 'learned':
            assert model is not None
            with torch.no_grad():
                action = float(model(torch.from_numpy(obs).float().unsqueeze(0)).numpy()[0, 0])
        elif policy_name == 'baseline':
            action = env.baseline_action()
        elif policy_name == 'expert':
            action = env.expert_action()
        else:
            raise ValueError(policy_name)
        obs, _, done, info = env.step(action)
        item = dict(info)
        item['action'] = float(action)
        frames.append(item)
    return frames


def draw_cup(ax, cx: float, fill: float, target: float, slosh: float, title: str, frame: int, total: int) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title, fontsize=11)

    cup_x0, cup_x1 = cx - 0.18, cx + 0.18
    cup_y0, cup_y1 = 0.12, 0.82
    ax.add_patch(Rectangle((cup_x0, cup_y0), cup_x1 - cup_x0, cup_y1 - cup_y0, fill=False, linewidth=2.0, edgecolor='black'))
    ax.plot([cup_x0, cup_x1], [cup_y1, cup_y1], color='black', linewidth=1.0, alpha=0.4)

    water_h = np.clip(fill, 0.0, 1.0) * (cup_y1 - cup_y0)
    y = cup_y0 + water_h
    xs = np.linspace(cup_x0 + 0.015, cup_x1 - 0.015, 60)
    wave = 0.012 * min(1.0, slosh / 0.25) * np.sin(np.linspace(0, 2 * np.pi, xs.size) + frame * 0.45)
    top = np.clip(y + wave, cup_y0, cup_y1)
    poly_xy = [(cup_x0 + 0.015, cup_y0), (cup_x1 - 0.015, cup_y0)] + list(zip(xs[::-1], top[::-1]))
    ax.add_patch(Polygon(poly_xy, closed=True, facecolor='#4aa3df', edgecolor='none', alpha=0.78))

    target_y = cup_y0 + target * (cup_y1 - cup_y0)
    ax.plot([cup_x0 - 0.03, cup_x1 + 0.03], [target_y, target_y], color='#d62728', linestyle='--', linewidth=1.4)

    ax.text(0.04, 0.94, f'step {frame + 1}/{total}', fontsize=9, transform=ax.transAxes)
    ax.text(0.04, 0.88, f'fill={fill:.2f} target={target:.2f}', fontsize=9, transform=ax.transAxes)
    ax.text(0.04, 0.82, f'slosh={slosh:.2f}', fontsize=9, transform=ax.transAxes)


def render_video(rollouts: Dict[str, List[Dict[str, float]]], output_path: Path, fps: int) -> None:
    max_len = max(len(v) for v in rollouts.values())
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), dpi=130)
    writer = FFMpegWriter(fps=fps, metadata={'title': 'VLA-Fluid rollout comparison'})
    names = [('learned', 'Learned VLA-Fluid'), ('baseline', 'Fixed-rate baseline'), ('expert', 'Expert upper bound')]
    with writer.saving(fig, str(output_path), dpi=130):
        for frame in range(max_len):
            for ax, (key, title) in zip(axes, names):
                ax.clear()
                rollout = rollouts[key]
                info = rollout[min(frame, len(rollout) - 1)]
                final = rollout[-1]
                suffix = 'success' if final['success'] else 'fail'
                draw_cup(ax, 0.5, info['fill'], info['target_fill'], info['slosh'], f'{title} ({suffix})', frame, len(rollout))
            fig.tight_layout()
            writer.grab_frame()
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', default='outputs/overnight_vla_fluid')
    parser.add_argument('--target-fill', type=float, default=0.70)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--fps', type=int, default=12)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    env_cfg = FluidKitchenConfig.from_dict(load_yaml(root / 'configs/env_fluid.yaml'))
    train_cfg = load_yaml(root / 'configs/train_vla.yaml')
    output_dir = ensure_dir(root / args.output_dir)
    model = load_model(root, output_dir, FluidKitchenSim.obs_dim, train_cfg)

    rollouts = {
        'learned': collect_rollout(env_cfg, 'learned', model, args.seed, args.target_fill),
        'baseline': collect_rollout(env_cfg, 'baseline', None, args.seed, args.target_fill),
        'expert': collect_rollout(env_cfg, 'expert', None, args.seed, args.target_fill),
    }
    summary = {
        key: {
            'steps': len(value),
            'success': bool(value[-1]['success']),
            'spilled': bool(value[-1]['spilled']),
            'final_fill': float(value[-1]['fill']),
            'target_fill': float(value[-1]['target_fill']),
            'fill_error': float(value[-1]['fill_error']),
            'peak_slosh': float(max(v['slosh'] for v in value)),
        }
        for key, value in rollouts.items()
    }
    write_json(output_dir / 'rollout_video_summary.json', summary)
    output_path = output_dir / 'rollout_comparison.mp4'
    render_video(rollouts, output_path, args.fps)
    print(f'Video written to: {output_path}')
    print(summary)


if __name__ == '__main__':
    main()
