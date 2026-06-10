from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Plot 4090/H200 OpenVLA LoRA benchmark comparison from benchmark.json files.')
    parser.add_argument('--benchmarks', nargs='+', default=['outputs/benchmarks/rtx4090_openvla_lora_dagger_balanced/benchmark.json'])
    parser.add_argument('--labels', nargs='*', default=None)
    parser.add_argument('--output', default='outputs/benchmarks/openvla_lora_cloud_comparison.png')
    parser.add_argument('--summary-json', default='outputs/benchmarks/openvla_lora_cloud_comparison.json')
    return parser.parse_args()


def load(path: Path) -> Dict[str, Any]:
    with path.open('r', encoding='utf-8') as f:
        return json.load(f)


def default_label(row: Dict[str, Any], path: Path) -> str:
    gpu_rows = row.get('hardware', {}).get('nvidia_smi') or []
    if gpu_rows:
        name = gpu_rows[0].get('name', path.parent.name)
        if '4090' in name:
            return 'RTX 4090'
        if 'H200' in name:
            return 'H200'
        return str(name)
    return path.parent.name


def gpu0_trace_summary(benchmark_path: Path) -> Dict[str, float]:
    trace_path = benchmark_path.parent / 'gpu_trace.csv'
    if not trace_path.exists():
        return {}
    util = []
    mem = []
    power = []
    with trace_path.open('r', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            if int(row.get('index', -1)) != 0:
                continue
            util.append(float(row['gpu_util_percent']))
            mem.append(float(row['memory_used_mib']) / 1024.0)
            power.append(float(row['power_draw_w']))
    if not util:
        return {}
    return {
        'gpu0_util_mean_percent': float(np.mean(util)),
        'gpu0_util_max_percent': float(np.max(util)),
        'gpu0_memory_used_max_gb': float(np.max(mem)),
        'gpu0_power_draw_mean_w': float(np.mean(power)),
        'gpu0_trace_samples': int(len(util)),
    }


def main() -> None:
    args = parse_args()
    paths = [ROOT / p for p in args.benchmarks]
    rows = [load(p) for p in paths]
    labels = args.labels if args.labels else [default_label(row, path) for row, path in zip(rows, paths)]
    if len(labels) != len(rows):
        raise ValueError('--labels length must match --benchmarks length')

    summary = []
    for label, path, row in zip(labels, paths, rows):
        throughput = row.get('throughput', {})
        gpu = row.get('gpu_runtime', {})
        gpu0 = gpu0_trace_summary(path)
        summary.append({
            'label': label,
            'path': str(path),
            'samples_per_s': float(throughput.get('samples_per_s', 0.0)),
            'optimizer_steps_per_s': float(throughput.get('optimizer_steps_per_s', 0.0)),
            'avg_optimizer_step_s': float(throughput.get('avg_optimizer_step_s', 0.0)),
            'gpu_util_mean_percent': float(gpu0.get('gpu0_util_mean_percent', gpu.get('gpu_util_mean_percent', 0.0))),
            'gpu_util_max_percent': float(gpu0.get('gpu0_util_max_percent', gpu.get('gpu_util_max_percent', 0.0))),
            'memory_used_max_gb': float(gpu0.get('gpu0_memory_used_max_gb', gpu.get('memory_used_max_gb', 0.0))),
            'power_draw_mean_w': float(gpu0.get('gpu0_power_draw_mean_w', gpu.get('power_draw_mean_w', 0.0))),
            'gpu_trace_scope': 'gpu0' if gpu0 else 'benchmark_json',
        })

    metrics = [
        ('samples_per_s', 'Samples / s'),
        ('optimizer_steps_per_s', 'Optimizer steps / s'),
        ('gpu_util_mean_percent', 'Mean GPU util (%)'),
        ('memory_used_max_gb', 'Peak memory used (GB)'),
    ]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 4.0))
    if len(metrics) == 1:
        axes = [axes]
    colors = ['#2d6cdf', '#d95f02', '#1b9e77', '#7570b3']
    x = np.arange(len(summary))
    for ax, (key, title) in zip(axes, metrics):
        vals = [item[key] for item in summary]
        ax.bar(x, vals, color=colors[:len(summary)])
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha='right')
        ax.set_title(title)
        for idx, val in enumerate(vals):
            ax.text(idx, val, f'{val:.2f}', ha='center', va='bottom', fontsize=9)
        ax.grid(axis='y', alpha=0.25)
    fig.suptitle('OpenVLA LoRA training benchmark: same config, same data manifest', fontsize=12)
    fig.tight_layout()
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)

    summary_json = ROOT / args.summary_json
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps({'benchmarks': summary, 'plot': str(output)}, indent=2, sort_keys=True), encoding='utf-8')
    print(json.dumps({'benchmarks': summary, 'plot': str(output), 'summary_json': str(summary_json)}, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
