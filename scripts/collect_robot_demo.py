from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Circle, Polygon, Rectangle
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.fluid_kitchen import FluidKitchenConfig, FluidKitchenSim
from utils.logger import ensure_dir, write_json


def load_env_config(root: Path) -> FluidKitchenConfig:
    with (root / 'configs/env_fluid.yaml').open('r', encoding='utf-8') as f:
        return FluidKitchenConfig.from_dict(yaml.safe_load(f) or {})


def collect_episode(env_cfg: FluidKitchenConfig, seed: int, target_fill: float) -> Dict[str, object]:
    env = FluidKitchenSim(env_cfg, seed=seed)
    obs = env.reset(target_fill=target_fill)
    observations: List[np.ndarray] = []
    actions: List[float] = []
    infos: List[Dict[str, float]] = []
    done = False
    while not done:
        action = env.expert_action()
        observations.append(obs.copy())
        actions.append(float(action))
        obs, _, done, info = env.step(action)
        infos.append(info)
    return {
        'observations': np.asarray(observations, dtype=np.float32),
        'actions': np.asarray(actions, dtype=np.float32).reshape(-1, 1),
        'infos': infos,
    }


def arm_points(angle: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    base = np.array([0.18, 0.24])
    shoulder = base + np.array([0.18, 0.22])
    wrist = shoulder + np.array([0.28 * np.cos(0.45), 0.28 * np.sin(0.45)])
    cup_center = wrist + np.array([0.10 * np.cos(angle - 1.15), 0.10 * np.sin(angle - 1.15)])
    return base, shoulder, wrist, cup_center


def draw_source_cup(ax, center: np.ndarray, angle: float, fill: float) -> None:
    w, h = 0.12, 0.18
    rect = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    pts = rect @ rot.T + center
    ax.add_patch(Polygon(pts, closed=True, fill=False, edgecolor='black', linewidth=2.0))
    local_water = np.array([[-w * 0.42, -h * 0.42], [w * 0.42, -h * 0.42], [w * 0.42, -h * 0.42 + h * 0.75 * max(0.0, 1.0 - fill)], [-w * 0.42, -h * 0.42 + h * 0.75 * max(0.0, 1.0 - fill)]])
    water = local_water @ rot.T + center
    ax.add_patch(Polygon(water, closed=True, facecolor='#4aa3df', alpha=0.55, edgecolor='none'))


def draw_target_cup(ax, fill: float, target: float, slosh: float, frame: int) -> None:
    x0, x1 = 0.68, 0.88
    y0, y1 = 0.16, 0.62
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor='black', linewidth=2.0))
    water_h = np.clip(fill, 0.0, 1.0) * (y1 - y0)
    xs = np.linspace(x0 + 0.01, x1 - 0.01, 48)
    wave = 0.012 * min(1.0, slosh / 0.25) * np.sin(np.linspace(0, 2 * np.pi, xs.size) + frame * 0.45)
    top = np.clip(y0 + water_h + wave, y0, y1)
    poly = [(x0 + 0.01, y0), (x1 - 0.01, y0)] + list(zip(xs[::-1], top[::-1]))
    ax.add_patch(Polygon(poly, closed=True, facecolor='#4aa3df', edgecolor='none', alpha=0.78))
    ty = y0 + target * (y1 - y0)
    ax.plot([x0 - 0.02, x1 + 0.02], [ty, ty], '--', color='#d62728', linewidth=1.4)


def draw_frame(ax, info: Dict[str, float], action: float, frame: int, total: int) -> None:
    ax.clear()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('Expert data collection: robot pouring demo', fontsize=12)
    ax.plot([0.05, 0.95], [0.12, 0.12], color='black', linewidth=1.0)

    angle = info['angle']
    base, shoulder, wrist, cup_center = arm_points(angle)
    ax.plot([base[0], shoulder[0]], [base[1], shoulder[1]], color='#555555', linewidth=8, solid_capstyle='round')
    ax.plot([shoulder[0], wrist[0]], [shoulder[1], wrist[1]], color='#777777', linewidth=7, solid_capstyle='round')
    for p in [base, shoulder, wrist]:
        ax.add_patch(Circle(p, 0.025, facecolor='#eeeeee', edgecolor='black', linewidth=1.5))
    ax.plot([wrist[0], cup_center[0]], [wrist[1], cup_center[1]], color='#333333', linewidth=3)

    draw_source_cup(ax, cup_center, -angle + 0.2, info['fill'])
    draw_target_cup(ax, info['fill'], info['target_fill'], info['slosh'], frame)

    if angle > 0.45 and info['fill'] < 0.98:
        stream_x = [cup_center[0] + 0.02, 0.78]
        stream_y = [cup_center[1] - 0.06, 0.62]
        ax.plot(stream_x, stream_y, color='#4aa3df', linewidth=2.0, alpha=0.8)

    status = 'success' if info['success'] else 'collecting'
    ax.text(0.04, 0.93, f'step {frame + 1}/{total}  action={action:+.2f}', fontsize=9)
    ax.text(0.04, 0.88, f'target={info["target_fill"]:.2f}  fill={info["fill"]:.2f}  error={info["fill_error"]:.3f}', fontsize=9)
    ax.text(0.04, 0.83, f'slosh={info["slosh"]:.2f}  status={status}', fontsize=9)


def render_episode(infos: List[Dict[str, float]], actions: np.ndarray, output_path: Path, fps: int) -> None:
    fig, ax = plt.subplots(figsize=(7, 5), dpi=140)
    writer = FFMpegWriter(fps=fps, metadata={'title': 'VLA-Fluid robot data collection demo'})
    with writer.saving(fig, str(output_path), dpi=140):
        for i, info in enumerate(infos):
            draw_frame(ax, info, float(actions[i, 0]), i, len(infos))
            fig.tight_layout()
            writer.grab_frame()
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--target-fill', type=float, default=0.70)
    parser.add_argument('--output-dir', default='data/robot_demos/demo_000')
    parser.add_argument('--fps', type=int, default=12)
    args = parser.parse_args()

    env_cfg = load_env_config(ROOT)
    output_dir = ensure_dir(ROOT / args.output_dir)
    episode = collect_episode(env_cfg, args.seed, args.target_fill)
    infos = episode['infos']
    observations = episode['observations']
    actions = episode['actions']

    np.savez_compressed(output_dir / 'episode.npz', observations=observations, actions=actions)
    final = infos[-1]
    summary = {
        'seed': args.seed,
        'steps': len(infos),
        'target_fill': float(final['target_fill']),
        'final_fill': float(final['fill']),
        'fill_error': float(final['fill_error']),
        'peak_slosh': float(max(i['slosh'] for i in infos)),
        'success': bool(final['success']),
        'spilled': bool(final['spilled']),
        'policy': 'expert_controller',
        'data_format': 'observations: [fill, slosh, deformation, sin(angle), cos(angle), angular_velocity, target_fill, remaining_to_target]; actions: normalized angular velocity',
    }
    write_json(output_dir / 'summary.json', summary)
    with (output_dir / 'trajectory.jsonl').open('w', encoding='utf-8') as f:
        for i, info in enumerate(infos):
            row = dict(info)
            row['step'] = i
            row['action'] = float(actions[i, 0])
            f.write(json.dumps(row, sort_keys=True) + '\n')

    video_path = output_dir / 'collection_robot_demo.mp4'
    render_episode(infos, actions, video_path, args.fps)
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f'Video written to: {video_path}')
    print(f'Data written to: {output_dir}')


if __name__ == '__main__':
    main()
