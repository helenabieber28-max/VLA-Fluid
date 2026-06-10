from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'collect_genesis_3d_demo.py'
PYTHON = os.environ.get('VLA_FLUID_PYTHON', sys.executable)


def run_one(
    idx: int,
    gpu_id: int,
    seed: int,
    target_fill: float,
    fps: int,
    out_root: Path,
    instruction: str,
    save_step_frames: bool,
) -> tuple[int, int]:
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    env.setdefault('PYOPENGL_PLATFORM', 'egl')
    out_dir = out_root / f'demo_{idx:05d}'
    cmd = [
        PYTHON,
        str(SCRIPT),
        '--seed', str(seed),
        '--target-fill', f'{target_fill:.4f}',
        '--fps', str(fps),
        '--output-dir', str(out_dir.relative_to(ROOT)),
        '--instruction', instruction,
    ]
    if not save_step_frames:
        cmd.append('--no-step-frames')
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    return idx, gpu_id


def aggregate_manifest(out_root: Path) -> dict[str, object]:
    manifest_path = out_root / 'manifest.jsonl'
    total_steps = 0
    demos = []
    with manifest_path.open('w', encoding='utf-8') as out_f:
        for demo_dir in sorted(p for p in out_root.glob('demo_*') if p.is_dir()):
            steps_path = demo_dir / 'vla_steps.jsonl'
            summary_path = demo_dir / 'summary.json'
            if not steps_path.exists():
                continue
            demo_id = demo_dir.name
            step_count = 0
            with steps_path.open('r', encoding='utf-8') as in_f:
                for line in in_f:
                    record = json.loads(line)
                    if record.get('image'):
                        record['image'] = str((demo_dir / record['image']).relative_to(out_root))
                    record['demo_id'] = demo_id
                    record['episode_dir'] = demo_id
                    out_f.write(json.dumps(record, sort_keys=True) + '\n')
                    step_count += 1
            total_steps += step_count
            demo_summary = {'demo_id': demo_id, 'steps': step_count}
            if summary_path.exists():
                with summary_path.open('r', encoding='utf-8') as f:
                    summary = json.load(f)
                demo_summary.update({
                    'target_fill': summary.get('target_fill'),
                    'final_fill': summary.get('final_fill'),
                    'success': summary.get('success'),
                    'spilled': summary.get('spilled'),
                })
            demos.append(demo_summary)

    successful = [d for d in demos if d.get('success') is True]
    spilled = [d for d in demos if d.get('spilled') is True]
    summary = {
        'manifest': manifest_path.name,
        'num_demos': len(demos),
        'num_steps': total_steps,
        'success_rate': len(successful) / len(demos) if demos else 0.0,
        'spill_rate': len(spilled) / len(demos) if demos else 0.0,
        'demos': demos,
        'sample_schema': 'image path relative to output root + instruction + timestep + state + normalized continuous action',
    }
    with (out_root / 'dataset_summary.json').open('w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description='Batch Genesis 3D demo collection across cloud GPUs.')
    parser.add_argument('--num-demos', type=int, default=1)
    parser.add_argument('--gpus', type=str, default='0,1,2,3')
    parser.add_argument('--workers-per-gpu', type=int, default=1)
    parser.add_argument('--seed-start', type=int, default=202600)
    parser.add_argument('--target-min', type=float, default=0.55)
    parser.add_argument('--target-max', type=float, default=0.85)
    parser.add_argument('--fps', type=int, default=24)
    parser.add_argument('--output-root', default='data/genesis_3d_demos_h200')
    parser.add_argument(
        '--instruction',
        default='Pour water into the target cup to the red target line without spilling.',
    )
    parser.add_argument(
        '--no-step-frames',
        action='store_true',
        help='Skip per-timestep JPEG export for storage-light smoke tests.',
    )
    args = parser.parse_args()

    gpu_ids = [int(x) for x in args.gpus.split(',') if x.strip()]
    if not gpu_ids:
        raise ValueError('No GPUs specified.')
    max_workers = len(gpu_ids) * args.workers_per_gpu
    out_root = ROOT / args.output_root
    out_root.mkdir(parents=True, exist_ok=True)

    futures = []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for idx in range(args.num_demos):
            gpu_id = gpu_ids[idx % len(gpu_ids)]
            seed = args.seed_start + idx
            if args.num_demos == 1:
                target = 0.5 * (args.target_min + args.target_max)
            else:
                frac = idx / (args.num_demos - 1)
                target = args.target_min + (args.target_max - args.target_min) * frac
            futures.append(pool.submit(
                run_one,
                idx,
                gpu_id,
                seed,
                target,
                args.fps,
                out_root,
                args.instruction,
                not args.no_step_frames,
            ))
        for fut in as_completed(futures):
            idx, gpu_id = fut.result()
            print(f'finished demo {idx:05d} on gpu {gpu_id}', flush=True)

    summary = aggregate_manifest(out_root)
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f'Batch data written to: {out_root}')


if __name__ == '__main__':
    main()
