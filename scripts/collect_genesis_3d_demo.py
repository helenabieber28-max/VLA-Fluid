from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')

import imageio.v2 as imageio
import numpy as np
import yaml
from scipy.spatial.transform import Rotation as R

import genesis as gs

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.fluid_kitchen import FluidKitchenConfig, FluidKitchenSim
from utils.logger import ensure_dir, write_json


def quat_xyzw_to_wxyz(q: np.ndarray) -> Tuple[float, float, float, float]:
    return (float(q[3]), float(q[0]), float(q[1]), float(q[2]))


def quat_from_z_to_vec(vec: np.ndarray) -> Tuple[float, float, float, float]:
    vec = np.asarray(vec, dtype=np.float64)
    norm = np.linalg.norm(vec)
    if norm < 1e-8:
        return (1.0, 0.0, 0.0, 0.0)
    target = vec / norm
    source = np.array([0.0, 0.0, 1.0])
    cross = np.cross(source, target)
    dot = float(np.clip(np.dot(source, target), -1.0, 1.0))
    if np.linalg.norm(cross) < 1e-8:
        if dot > 0:
            return (1.0, 0.0, 0.0, 0.0)
        return quat_xyzw_to_wxyz(R.from_rotvec(np.pi * np.array([1.0, 0.0, 0.0])).as_quat())
    angle = np.arccos(dot)
    axis = cross / np.linalg.norm(cross)
    return quat_xyzw_to_wxyz(R.from_rotvec(angle * axis).as_quat())


def quat_from_euler_deg(xyz: Tuple[float, float, float]) -> Tuple[float, float, float, float]:
    return quat_xyzw_to_wxyz(R.from_euler('xyz', xyz, degrees=True).as_quat())


def load_env_config() -> FluidKitchenConfig:
    with (ROOT / 'configs/env_fluid.yaml').open('r', encoding='utf-8') as f:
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


def add_box(scene, pos, size, color, fixed=True):
    return scene.add_entity(
        gs.morphs.Box(pos=pos, size=size, fixed=fixed, collision=False),
        material=gs.materials.Kinematic(),
        surface=gs.surfaces.Default(color=color),
    )


def add_cylinder(scene, pos, radius, height, color, fixed=True):
    return scene.add_entity(
        gs.morphs.Cylinder(pos=pos, radius=radius, height=height, fixed=fixed, collision=False),
        material=gs.materials.Kinematic(),
        surface=gs.surfaces.Default(color=color),
    )


def add_lab_kitchen_background(scene):
    # Geometry-only kitchen/lab context: cheap to render, but gives depth cues for videos.
    add_box(scene, (0.0, 0.50, 0.55), (1.9, 0.05, 1.0), (0.82, 0.84, 0.82, 1.0))
    add_box(scene, (0.0, 0.465, 0.23), (1.9, 0.025, 0.24), (0.50, 0.54, 0.56, 1.0))
    add_box(scene, (-0.62, 0.40, 0.88), (0.42, 0.10, 0.12), (0.36, 0.32, 0.27, 1.0))
    add_box(scene, (0.15, 0.40, 0.88), (0.42, 0.10, 0.12), (0.36, 0.32, 0.27, 1.0))
    add_box(scene, (0.67, 0.38, 0.86), (0.12, 0.10, 0.16), (0.10, 0.45, 0.95, 0.35))
    add_box(scene, (-0.40, 0.36, 0.70), (0.12, 0.08, 0.18), (0.85, 0.88, 0.92, 1.0))
    add_box(scene, (-0.18, 0.36, 0.70), (0.10, 0.08, 0.16), (0.90, 0.82, 0.62, 1.0))
    add_box(scene, (0.68, -0.43, 0.12), (0.42, 0.24, 0.18), (0.44, 0.46, 0.48, 1.0))
    add_box(scene, (-0.72, -0.42, 0.11), (0.38, 0.22, 0.16), (0.34, 0.35, 0.37, 1.0))
    add_box(scene, (0.02, -0.47, 0.64), (0.48, 0.03, 0.035), (0.95, 0.95, 0.82, 1.0))


def create_scene():
    if not getattr(gs, '_initialized', False):
        gs.init(backend=gs.gpu, logging_level='warning')
    scene = gs.Scene(
        show_viewer=False,
        renderer=gs.renderers.Rasterizer(),
        sim_options=gs.options.SimOptions(dt=0.02),
        kinematic_options=gs.options.KinematicOptions(dt=0.02),
        rigid_options=gs.options.RigidOptions(enable_collision=False, disable_constraint=True),
        vis_options=gs.options.VisOptions(show_world_frame=False),
    )

    scene.add_entity(
        gs.morphs.Plane(),
        material=gs.materials.Kinematic(),
        surface=gs.surfaces.Default(color=(0.74, 0.74, 0.70, 1.0)),
    )
    add_lab_kitchen_background(scene)
    add_box(scene, (0.0, 0.0, 0.03), (1.8, 1.2, 0.06), (0.58, 0.55, 0.50, 1.0))

    # Target cup: transparent-looking walls approximated with thin boxes.
    cup = {
        'back': add_box(scene, (0.48, 0.03, 0.32), (0.36, 0.025, 0.46), (0.92, 0.92, 0.95, 0.55)),
        'front': add_box(scene, (0.48, -0.21, 0.32), (0.36, 0.025, 0.46), (0.92, 0.92, 0.95, 0.55)),
        'left': add_box(scene, (0.29, -0.09, 0.32), (0.025, 0.24, 0.46), (0.92, 0.92, 0.95, 0.55)),
        'right': add_box(scene, (0.67, -0.09, 0.32), (0.025, 0.24, 0.46), (0.92, 0.92, 0.95, 0.55)),
        'water': add_box(scene, (0.48, -0.09, 0.12), (0.32, 0.20, 0.02), (0.10, 0.45, 0.95, 0.85)),
        'target': add_box(scene, (0.48, -0.09, 0.12), (0.39, 0.012, 0.012), (0.95, 0.10, 0.10, 1.0)),
    }

    # Robot and source cup visual pieces.
    robot = {
        'base': add_cylinder(scene, (-0.55, -0.05, 0.08), 0.10, 0.16, (0.25, 0.25, 0.28, 1.0)),
        'arm1': add_cylinder(scene, (-0.42, -0.02, 0.30), 0.035, 0.45, (0.40, 0.42, 0.46, 1.0)),
        'arm2': add_cylinder(scene, (-0.18, -0.02, 0.48), 0.030, 0.42, (0.50, 0.52, 0.56, 1.0)),
        'wrist': add_cylinder(scene, (0.04, -0.02, 0.52), 0.040, 0.08, (0.20, 0.20, 0.22, 1.0)),
        'source_cup': add_cylinder(scene, (0.15, -0.04, 0.56), 0.085, 0.18, (0.93, 0.93, 0.96, 0.80)),
        'source_water': add_cylinder(scene, (0.15, -0.04, 0.52), 0.070, 0.08, (0.10, 0.45, 0.95, 0.80)),
    }

    stream = [add_cylinder(scene, (0.0, 0.0, -1.0), 0.010, 0.09, (0.08, 0.44, 0.95, 1.0)) for _ in range(12)]

    cam = scene.add_camera(res=(960, 640), pos=(1.65, -1.85, 1.18), lookat=(0.05, -0.05, 0.36), fov=40)
    scene.build(compile_kernels=False)
    return scene, cam, cup, robot, stream


def segment_pose(p0: np.ndarray, p1: np.ndarray):
    mid = (p0 + p1) / 2.0
    quat = quat_from_z_to_vec(p1 - p0)
    return mid, quat


def update_scene(cup, robot, stream, info: Dict[str, float], frame_idx: int) -> None:
    fill = float(np.clip(info['fill'], 0.0, 1.0))
    target = float(info['target_fill'])
    angle = float(info['angle'])
    slosh = float(info['slosh'])

    # Update target water height and target marker.
    water_h = max(0.012, 0.42 * fill)
    cup['water'].set_pos((0.48, -0.09, 0.09 + water_h / 2.0), zero_velocity=True)
    cup['water'].set_quat(quat_from_euler_deg((0.0, 0.0, 2.0 * np.sin(frame_idx * 0.35) * min(1.0, slosh / 0.25))), zero_velocity=True, relative=False)
    cup['target'].set_pos((0.48, -0.215, 0.09 + 0.42 * target), zero_velocity=True)

    # Kinematic arm points.
    base_top = np.array([-0.55, -0.05, 0.16])
    shoulder = np.array([-0.42, -0.02, 0.42])
    wrist = np.array([0.03, -0.03, 0.58])
    pour_tip = np.array([0.25, -0.05, 0.58])
    cup_center = pour_tip + np.array([0.00, 0.00, -0.02])

    for key, p0, p1 in [
        ('arm1', base_top, shoulder),
        ('arm2', shoulder, wrist),
        ('wrist', wrist + np.array([-0.04, 0.0, 0.0]), wrist + np.array([0.04, 0.0, 0.0])),
    ]:
        mid, quat = segment_pose(p0, p1)
        robot[key].set_pos(tuple(mid), zero_velocity=True)
        robot[key].set_quat(quat, zero_velocity=True, relative=False)

    # Source cup tilts around its local Y axis as pouring angle increases.
    tilt_deg = -np.degrees(angle) + 18.0
    source_quat = quat_from_euler_deg((0.0, tilt_deg, 0.0))
    robot['source_cup'].set_pos(tuple(cup_center), zero_velocity=True)
    robot['source_cup'].set_quat(source_quat, zero_velocity=True, relative=False)
    source_water_h = max(0.015, 0.10 * (1.0 - fill))
    robot['source_water'].set_pos(tuple(cup_center + np.array([0.0, 0.0, -0.02])), zero_velocity=True)
    robot['source_water'].set_quat(source_quat, zero_velocity=True, relative=False)

    # Visual stream particles appear once the cup is sufficiently tilted.
    active = angle > 0.42 and fill < 0.99
    start = cup_center + np.array([0.075, 0.0, -0.055])
    end = np.array([0.48, -0.09, 0.54])
    for i, particle in enumerate(stream):
        if active:
            phase = ((frame_idx * 0.08) + i / len(stream)) % 1.0
            pos = (1 - phase) * start + phase * end
            pos[2] -= 0.10 * np.sin(np.pi * phase)
            particle.set_pos(tuple(pos), zero_velocity=True)
            particle.set_quat(quat_from_z_to_vec(end - start), zero_velocity=True, relative=False)
        else:
            particle.set_pos((0.0, 0.0, -1.0), zero_velocity=True)


def render_demo(episode: Dict[str, object], output_dir: Path, fps: int, save_step_frames: bool) -> List[str]:
    infos: List[Dict[str, float]] = episode['infos']  # type: ignore[assignment]
    scene, cam, cup, robot, stream = create_scene()
    frames = []
    frame_paths: List[str] = []
    frames_dir = output_dir / 'frames'
    if save_step_frames:
        frames_dir.mkdir(parents=True, exist_ok=True)
    for i, info in enumerate(infos):
        update_scene(cup, robot, stream, info, i)
        scene.step()
        rgb, *_ = cam.render(rgb=True, depth=False, segmentation=False, normal=False)
        frames.append(rgb)
        if save_step_frames:
            rel_path = Path('frames') / f'frame_{i:06d}.jpg'
            imageio.imwrite(output_dir / rel_path, rgb, quality=90)
            frame_paths.append(rel_path.as_posix())
        else:
            frame_paths.append('')
    video_path = output_dir / 'genesis_robot_collection.mp4'
    imageio.mimsave(video_path, frames, fps=fps, quality=8)
    print(f'Video written to: {video_path}')
    print(f'First frame checksum: {int(frames[0].sum())}')
    return frame_paths


def write_vla_steps(
    output_dir: Path,
    observations: np.ndarray,
    actions: np.ndarray,
    infos: List[Dict[str, float]],
    frame_paths: List[str],
    instruction: str,
    dt: float,
) -> Path:
    """Write one supervised VLA record per environment step.

    These records are intentionally simple: image path, language instruction,
    numeric state, normalized continuous action, and explicit time metadata.
    A later OpenVLA/LoRA loader can map this JSONL into its preferred tensor
    format without needing to replay the simulator.
    """
    steps_path = output_dir / 'vla_steps.jsonl'
    with steps_path.open('w', encoding='utf-8') as f:
        for i, info in enumerate(infos):
            timestamp_s = float(i * dt)
            record = {
                'step': i,
                'timestamp_s': timestamp_s,
                'dt': float(dt),
                'image': frame_paths[i] if i < len(frame_paths) and frame_paths[i] else None,
                'instruction': instruction,
                'observation': observations[i].astype(float).tolist(),
                'state': {
                    'fill': float(info['fill']),
                    'target_fill': float(info['target_fill']),
                    'fill_error': float(info['fill_error']),
                    'slosh': float(info['slosh']),
                    'deformation': float(info['deformation']),
                    'angle_rad': float(info['angle']),
                    'spilled': bool(info['spilled']),
                    'success': bool(info['success']),
                },
                'action': {
                    'normalized_angular_velocity': float(actions[i, 0]),
                },
                'action_format': 'normalized source-cup angular velocity in [-1, 1]',
            }
            f.write(json.dumps(record, sort_keys=True) + '\n')
    return steps_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--target-fill', type=float, default=0.70)
    parser.add_argument('--output-dir', default='data/genesis_3d_demos/demo_000')
    parser.add_argument('--fps', type=int, default=24)
    parser.add_argument(
        '--instruction',
        default='Pour water into the target cup to the red target line without spilling.',
    )
    parser.add_argument(
        '--no-step-frames',
        action='store_true',
        help='Skip writing per-timestep JPEG frames while still writing the MP4 and numeric episode data.',
    )
    args = parser.parse_args()

    output_dir = ensure_dir(ROOT / args.output_dir)
    env_cfg = load_env_config()
    episode = collect_episode(env_cfg, args.seed, args.target_fill)
    observations = episode['observations']
    actions = episode['actions']
    infos: List[Dict[str, float]] = episode['infos']  # type: ignore[assignment]

    np.savez_compressed(output_dir / 'episode.npz', observations=observations, actions=actions)
    with (output_dir / 'trajectory.jsonl').open('w', encoding='utf-8') as f:
        for i, info in enumerate(infos):
            row = dict(info)
            row['step'] = i
            row['action'] = float(actions[i, 0])
            row['cloud_simulator'] = 'genesis-world-3d-headless'
            f.write(json.dumps(row, sort_keys=True) + '\n')

    frame_paths = render_demo(episode, output_dir, args.fps, save_step_frames=not args.no_step_frames)
    steps_path = write_vla_steps(
        output_dir,
        observations,
        actions,
        infos,
        frame_paths,
        instruction=args.instruction,
        dt=env_cfg.dt,
    )

    final = infos[-1]
    summary = {
        'simulator': 'Genesis 1.1.0 headless GPU rasterizer',
        'genesis_mode': 'kinematic_render_only_smoke_test',
        'cloud_hardware_target': '4x NVIDIA H200 SXM cloud GPUs',
        'robot_template': 'genesis_primitives_fast_prototype_kinematic; production target: Genesis Franka Panda or UR5e MJCF asset',
        'recommended_robot_assets': ['genesis/assets/xml/franka_sim/franka_panda_0.xml', 'genesis/assets/xml/universal_robots_ur5e/ur5e.xml'],
        'policy': 'expert_controller_for_demonstration_collection',
        'seed': args.seed,
        'steps': len(infos),
        'target_fill': float(final['target_fill']),
        'final_fill': float(final['fill']),
        'fill_error': float(final['fill_error']),
        'peak_slosh': float(max(i['slosh'] for i in infos)),
        'success': bool(final['success']),
        'spilled': bool(final['spilled']),
        'instruction': args.instruction,
        'step_frames_dir': 'frames' if not args.no_step_frames else None,
        'vla_steps_path': steps_path.name,
        'vla_sample_count': len(infos),
        'data_format': 'Per-timestep image + instruction + state + action records for VLA fine-tuning',
    }
    write_json(output_dir / 'summary.json', summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f'Data written to: {output_dir}')


if __name__ == '__main__':
    main()
