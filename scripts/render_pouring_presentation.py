from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Render a clear presentation video from closed-loop pouring trajectories.')
    parser.add_argument('--left-trajectory', default='outputs/openvla_closed_loop_before_h200_dagger_full/target_0.60_seed_9000/trajectory.jsonl')
    parser.add_argument('--right-trajectory', default='outputs/openvla_closed_loop_after_h200_dagger_full/target_0.60_seed_9000/trajectory.jsonl')
    parser.add_argument('--left-summary', default='outputs/openvla_closed_loop_before_h200_dagger_full/target_0.60_seed_9000/summary.json')
    parser.add_argument('--right-summary', default='outputs/openvla_closed_loop_after_h200_dagger_full/target_0.60_seed_9000/summary.json')
    parser.add_argument('--left-label', default='Before H200 DAgger')
    parser.add_argument('--right-label', default='After H200 DAgger')
    parser.add_argument('--output-dir', default='outputs/comparisons')
    parser.add_argument('--output-name', default='h200_dagger_pouring_clear_target060')
    parser.add_argument('--fps', type=int, default=12)
    parser.add_argument('--max-frames', type=int, default=160)
    return parser.parse_args()


def load_json(path: Path) -> Dict[str, Any]:
    with path.open('r', encoding='utf-8') as f:
        return json.load(f)


def load_traj(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f'Empty trajectory: {path}')
    return rows


def interp_row(rows: List[Dict[str, Any]], idx: int) -> Dict[str, Any]:
    return rows[min(idx, len(rows) - 1)]


def pt(x: float, y: float) -> Tuple[int, int]:
    return int(round(x)), int(round(y))


def draw_thick_line(draw: ImageDraw.ImageDraw, a: Tuple[float, float], b: Tuple[float, float], fill, width: int) -> None:
    draw.line([pt(*a), pt(*b)], fill=fill, width=width)
    r = width // 2
    for p in [a, b]:
        draw.ellipse((p[0] - r, p[1] - r, p[0] + r, p[1] + r), fill=fill)


def cup_polygon(cx: float, cy: float, w: float, h: float, angle: float) -> List[Tuple[int, int]]:
    # Cup local points, open top. Rotated around center.
    pts = np.asarray([
        [-w / 2, -h / 2],
        [w / 2, -h / 2],
        [w / 2, h / 2],
        [-w / 2, h / 2],
    ], dtype=np.float64)
    c, s = math.cos(angle), math.sin(angle)
    rot = np.asarray([[c, -s], [s, c]])
    out = pts @ rot.T + np.asarray([cx, cy])
    return [pt(x, y) for x, y in out]


def draw_target_cup(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, fill: float, target: float, spilled: bool) -> None:
    wall = (80, 92, 105)
    water = (38, 132, 230)
    target_color = (220, 42, 42)
    draw.rectangle((x, y, x + w, y + h), outline=wall, width=5)
    inner_pad = 8
    water_h = int(max(0, min(1, fill)) * (h - 2 * inner_pad))
    if water_h > 0:
        top = y + h - inner_pad - water_h
        draw.rectangle((x + inner_pad, top, x + w - inner_pad, y + h - inner_pad), fill=water)
        # Slosh wave.
        wave = []
        for i in range(x + inner_pad, x + w - inner_pad + 1, 8):
            yy = top + 4 * math.sin((i - x) * 0.08)
            wave.append((i, yy))
        if len(wave) > 1:
            draw.line(wave, fill=(180, 225, 255), width=3)
    ty = y + h - inner_pad - int(max(0, min(1, target)) * (h - 2 * inner_pad))
    draw.line((x - 10, ty, x + w + 10, ty), fill=target_color, width=4)
    draw.text((x + w + 14, ty - 10), 'target', fill=target_color)
    if spilled:
        draw.ellipse((x + w + 35, y + h - 18, x + w + 130, y + h + 12), fill=(70, 145, 220))
        draw.text((x + w + 38, y + h + 16), 'spill', fill=(180, 35, 35))


def draw_panel(row: Dict[str, Any], summary: Dict[str, Any], label: str, frame_idx: int, size=(960, 640)) -> Image.Image:
    W, H = size
    img = Image.new('RGB', size, (244, 246, 248))
    draw = ImageDraw.Draw(img)

    # Background and table.
    draw.rectangle((0, 0, W, H), fill=(245, 247, 249))
    draw.rectangle((0, 470, W, H), fill=(174, 169, 158))
    draw.rectangle((0, 450, W, 472), fill=(130, 132, 132))

    fill = float(row.get('fill', 0.0))
    target = float(row.get('target_fill', summary.get('target_fill', 0.7)))
    action = float(row.get('action', 0.0))
    angle = float(row.get('angle', 0.0))
    slosh = float(row.get('slosh', 0.0))
    spilled = bool(row.get('spilled', False))
    err = abs(target - fill)

    # Robot arm: exaggerated but driven by actual trajectory angle.
    base = np.asarray([190.0, 465.0])
    shoulder = np.asarray([270.0, 350.0])
    wrist = np.asarray([420.0, 315.0])
    tip = np.asarray([500.0, 305.0])
    pour_angle = -angle * 1.25
    # When action is negative and cup is clamped upright, show the wrist resisting/no pour.
    if angle <= 0.01 and action < 0:
        pour_angle = 0.0
    rot = np.asarray([[math.cos(pour_angle), -math.sin(pour_angle)], [math.sin(pour_angle), math.cos(pour_angle)]])
    cup_center = tip + np.asarray([34.0, -10.0])

    draw.ellipse((base[0] - 45, base[1] - 24, base[0] + 45, base[1] + 24), fill=(54, 58, 64))
    draw_thick_line(draw, base, shoulder, fill=(92, 103, 116), width=24)
    draw_thick_line(draw, shoulder, wrist, fill=(112, 124, 138), width=20)
    draw_thick_line(draw, wrist, tip, fill=(64, 70, 78), width=14)
    for p in [shoulder, wrist, tip]:
        draw.ellipse((p[0] - 18, p[1] - 18, p[0] + 18, p[1] + 18), fill=(42, 48, 56))

    # Source cup and water inside it.
    poly = cup_polygon(cup_center[0], cup_center[1], 95, 120, pour_angle)
    draw.polygon(poly, outline=(80, 92, 105), fill=(232, 238, 243))
    draw.line([poly[0], poly[1]], fill=(245, 247, 249), width=10)
    water_local = np.asarray([[-34, 15], [34, 15], [34, 46], [-34, 46]], dtype=np.float64)
    water_poly = water_local @ rot.T + cup_center
    draw.polygon([pt(x, y) for x, y in water_poly], fill=(38, 132, 230))

    # Stream appears when the cup angle/fill is actually pouring in the trajectory.
    pouring = (angle > 0.22 and action >= -0.2 and not spilled) or (fill > 0 and angle > 0.05)
    target_x, target_y, target_w, target_h = 645, 250, 160, 220
    if pouring:
        start = cup_center + np.asarray([55 * math.cos(pour_angle), 55 * math.sin(pour_angle)])
        end = np.asarray([target_x + target_w * 0.35, target_y + 35])
        for k in range(7):
            t = k / 6
            mid = start * (1 - t) + end * t + np.asarray([0, 28 * math.sin(t * math.pi)])
            r = 5 - min(k, 4) * 0.4
            draw.ellipse((mid[0] - r, mid[1] - r, mid[0] + r, mid[1] + r), fill=(40, 135, 230))

    draw_target_cup(draw, target_x, target_y, target_w, target_h, fill, target, spilled)

    # Status text and gauges.
    draw.rectangle((18, 18, W - 18, 92), fill=(255, 255, 255), outline=(218, 224, 230), width=2)
    draw.text((34, 32), label, fill=(20, 24, 30))
    draw.text((34, 58), f"target={target:.2f} fill={fill:.3f} error={err:.3f} action={action:+.3f} step={int(row.get('step', frame_idx))}", fill=(20, 24, 30))
    status = 'NO SPILL' if not spilled else 'SPILLED'
    status_color = (24, 128, 80) if not spilled else (190, 40, 40)
    draw.text((W - 150, 44), status, fill=status_color)

    # Progress bar.
    bx, by, bw, bh = 34, 112, 260, 18
    draw.rectangle((bx, by, bx + bw, by + bh), outline=(120, 130, 140), width=2)
    draw.rectangle((bx, by, bx + int(bw * min(fill, 1.0)), by + bh), fill=(38, 132, 230))
    draw.line((bx + int(bw * min(target, 1.0)), by - 5, bx + int(bw * min(target, 1.0)), by + bh + 5), fill=(220, 42, 42), width=3)

    return img


def side_by_side(left: Image.Image, right: Image.Image) -> np.ndarray:
    gap = Image.new('RGB', (8, left.height), (235, 238, 242))
    out = Image.new('RGB', (left.width + gap.width + right.width, left.height), (255, 255, 255))
    out.paste(left, (0, 0))
    out.paste(gap, (left.width, 0))
    out.paste(right, (left.width + gap.width, 0))
    return np.asarray(out)


def main() -> None:
    args = parse_args()
    left_rows = load_traj(ROOT / args.left_trajectory)
    right_rows = load_traj(ROOT / args.right_trajectory)
    left_summary = load_json(ROOT / args.left_summary)
    right_summary = load_json(ROOT / args.right_summary)
    out_dir = ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    n = min(max(len(left_rows), len(right_rows)), args.max_frames)
    frames = []
    for i in range(n):
        lf = draw_panel(interp_row(left_rows, i), left_summary, args.left_label, i)
        rf = draw_panel(interp_row(right_rows, i), right_summary, args.right_label, i)
        frames.append(side_by_side(lf, rf))
    mp4 = out_dir / f'{args.output_name}.mp4'
    imageio.mimsave(mp4, frames, fps=args.fps, quality=8, macro_block_size=16)
    key = np.concatenate([frames[0], frames[len(frames)//2], frames[-1]], axis=0)
    jpg = out_dir / f'{args.output_name}_keyframes.jpg'
    Image.fromarray(key).save(jpg, quality=92)
    summary = {
        'left': left_summary,
        'right': right_summary,
        'artifacts': {'video': str(mp4), 'keyframes': str(jpg)},
        'note': 'Presentation render generated from closed-loop trajectory.jsonl; robot/cup drawing is schematic, state/action/fill/spill are from the rollout.',
    }
    metrics = out_dir / f'{args.output_name}_metrics.json'
    metrics.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding='utf-8')
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
