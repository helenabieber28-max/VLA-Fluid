from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Create side-by-side closed-loop rollout comparison videos and a summary image.')
    parser.add_argument('--left-video', default='outputs/openvla_closed_loop_episode_holdout/target_0.70_seed_9000/closed_loop.mp4')
    parser.add_argument('--right-video', default='outputs/openvla_closed_loop_dagger_round1_balanced/target_0.70_seed_9000/closed_loop.mp4')
    parser.add_argument('--left-summary', default='outputs/openvla_closed_loop_episode_holdout/target_0.70_seed_9000/summary.json')
    parser.add_argument('--right-summary', default='outputs/openvla_closed_loop_dagger_round1_balanced/target_0.70_seed_9000/summary.json')
    parser.add_argument('--left-label', default='Before DAgger: episode-heldout LoRA')
    parser.add_argument('--right-label', default='After DAgger: balanced round1')
    parser.add_argument('--output-dir', default='outputs/comparisons')
    parser.add_argument('--output-name', default='closed_loop_before_after_dagger')
    parser.add_argument('--fps', type=int, default=12)
    parser.add_argument('--max-frames', type=int, default=180)
    return parser.parse_args()


def load_json(path: Path) -> Dict[str, Any]:
    with path.open('r', encoding='utf-8') as f:
        return json.load(f)


def ensure_rgb(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        frame = np.stack([frame] * 3, axis=-1)
    if frame.shape[-1] == 4:
        frame = frame[..., :3]
    return frame.astype(np.uint8)


def resize_to_height(frame: np.ndarray, height: int) -> np.ndarray:
    img = Image.fromarray(ensure_rgb(frame)).convert('RGB')
    width = int(round(img.width * height / img.height))
    return np.asarray(img.resize((width, height), Image.BILINEAR))


def draw_banner(frame: np.ndarray, label: str, summary: Dict[str, Any]) -> np.ndarray:
    img = Image.fromarray(frame).convert('RGB')
    draw = ImageDraw.Draw(img)
    target = float(summary.get('target_fill', 0.0))
    fill = float(summary.get('final_fill', 0.0))
    err = float(summary.get('fill_error', 0.0))
    steps = int(summary.get('steps', 0))
    spilled = bool(summary.get('spilled', False))
    success = bool(summary.get('success', False))
    lines = [
        label,
        f'target={target:.2f} final={fill:.3f} error={err:.3f} steps={steps}',
        f'success={success} spill={spilled}',
    ]
    x, y = 10, 10
    for line in lines:
        bbox = draw.textbbox((x, y), line)
        draw.rectangle((bbox[0] - 5, bbox[1] - 4, bbox[2] + 5, bbox[3] + 4), fill=(255, 255, 255))
        draw.text((x, y), line, fill=(0, 0, 0))
        y += 20
    return np.asarray(img)


def read_video(path: Path, max_frames: int) -> List[np.ndarray]:
    frames: List[np.ndarray] = []
    reader = imageio.get_reader(path)
    try:
        for i, frame in enumerate(reader):
            if i >= max_frames:
                break
            frames.append(ensure_rgb(frame))
    finally:
        reader.close()
    if not frames:
        raise ValueError(f'No frames read from {path}')
    return frames


def side_by_side(left: np.ndarray, right: np.ndarray, gap: int = 8) -> np.ndarray:
    h = min(left.shape[0], right.shape[0])
    left = resize_to_height(left, h)
    right = resize_to_height(right, h)
    gap_arr = np.full((h, gap, 3), 245, dtype=np.uint8)
    return np.concatenate([left, gap_arr, right], axis=1)


def main() -> None:
    args = parse_args()
    left_video = ROOT / args.left_video
    right_video = ROOT / args.right_video
    left_summary = load_json(ROOT / args.left_summary)
    right_summary = load_json(ROOT / args.right_summary)
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    left_frames = read_video(left_video, args.max_frames)
    right_frames = read_video(right_video, args.max_frames)
    n = max(len(left_frames), len(right_frames))
    height = min(left_frames[0].shape[0], right_frames[0].shape[0])
    combined: List[np.ndarray] = []
    for i in range(n):
        lf = left_frames[min(i, len(left_frames) - 1)]
        rf = right_frames[min(i, len(right_frames) - 1)]
        lf = draw_banner(resize_to_height(lf, height), args.left_label, left_summary)
        rf = draw_banner(resize_to_height(rf, height), args.right_label, right_summary)
        combined.append(side_by_side(lf, rf))

    mp4_path = output_dir / f'{args.output_name}.mp4'
    imageio.mimsave(mp4_path, combined, fps=args.fps, quality=8)

    key_indices = sorted(set([0, len(combined) // 2, len(combined) - 1]))
    contact = np.concatenate([combined[i] for i in key_indices], axis=0)
    jpg_path = output_dir / f'{args.output_name}_keyframes.jpg'
    Image.fromarray(contact).save(jpg_path, quality=92)

    metrics = {
        'left': {'video': str(left_video), 'summary': left_summary},
        'right': {'video': str(right_video), 'summary': right_summary},
        'delta': {
            'fill_error': float(right_summary.get('fill_error', 0.0)) - float(left_summary.get('fill_error', 0.0)),
            'final_fill': float(right_summary.get('final_fill', 0.0)) - float(left_summary.get('final_fill', 0.0)),
            'steps': int(right_summary.get('steps', 0)) - int(left_summary.get('steps', 0)),
        },
        'artifacts': {'comparison_video': str(mp4_path), 'keyframes': str(jpg_path)},
    }
    json_path = output_dir / f'{args.output_name}_metrics.json'
    json_path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding='utf-8')
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
