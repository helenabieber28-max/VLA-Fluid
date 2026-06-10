from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from transformers import AutoConfig, AutoModelForVision2Seq, AutoProcessor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.openvla_lora_finetune import (  # noqa: E402
    ActionTokenizer,
    LoraRunConfig,
    ManifestActionDataset,
    OpenVLACollator,
    inject_lora,
    load_yaml,
    move_batch_to_device,
    set_seed,
    trainable_parameter_summary,
)
from utils.logger import ensure_dir, write_json  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Benchmark OpenVLA LoRA training throughput with the same data/model path on 4090 or H200.')
    parser.add_argument('--config', default='configs/train_openvla_lora_dagger_round1_balanced.yaml')
    parser.add_argument('--output-dir', default='outputs/benchmarks/openvla_lora_current_gpu')
    parser.add_argument('--optimizer-steps', type=int, default=10)
    parser.add_argument('--warmup-microbatches', type=int, default=2)
    parser.add_argument('--max-samples', type=int, default=512)
    parser.add_argument('--num-workers', type=int, default=None)
    parser.add_argument('--poll-interval', type=float, default=0.5)
    parser.add_argument('--no-backward', action='store_true', help='Forward-only benchmark, mainly for debugging.')
    return parser.parse_args()


def dtype_from_name(name: str) -> torch.dtype:
    if name == 'bfloat16':
        return torch.bfloat16
    if name == 'float16':
        return torch.float16
    return torch.float32


def query_gpu_once() -> Dict[str, Any]:
    if not torch.cuda.is_available():
        return {'cuda_available': False}
    props = torch.cuda.get_device_properties(0)
    info: Dict[str, Any] = {
        'cuda_available': True,
        'torch_cuda_device_name': props.name,
        'torch_cuda_total_memory_gb': float(props.total_memory / (1024 ** 3)),
        'torch_cuda_capability': list(props.major_minor) if hasattr(props, 'major_minor') else [props.major, props.minor],
    }
    try:
        out = subprocess.check_output([
            'nvidia-smi',
            '--query-gpu=name,memory.total,memory.used,utilization.gpu,power.draw',
            '--format=csv,noheader,nounits',
        ], text=True, stderr=subprocess.DEVNULL)
        rows = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 5:
                rows.append({
                    'name': parts[0],
                    'memory_total_mib': float(parts[1]),
                    'memory_used_mib': float(parts[2]),
                    'utilization_gpu_percent': float(parts[3]),
                    'power_draw_w': float(parts[4]),
                })
        info['nvidia_smi'] = rows
    except Exception as exc:
        info['nvidia_smi_error'] = repr(exc)
    return info


class GPUPoller:
    def __init__(self, output_csv: Path, interval: float):
        self.output_csv = output_csv
        self.interval = float(interval)
        self.rows: List[Dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5.0)
        if not self.rows:
            return
        with self.output_csv.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(self.rows[0].keys()))
            writer.writeheader()
            writer.writerows(self.rows)

    def _run(self) -> None:
        while not self._stop.is_set():
            timestamp = time.time()
            try:
                out = subprocess.check_output([
                    'nvidia-smi',
                    '--query-gpu=index,name,memory.used,memory.total,utilization.gpu,utilization.memory,power.draw',
                    '--format=csv,noheader,nounits',
                ], text=True, stderr=subprocess.DEVNULL)
                for line in out.strip().splitlines():
                    parts = [p.strip() for p in line.split(',')]
                    if len(parts) >= 7:
                        self.rows.append({
                            'timestamp': timestamp,
                            'index': int(parts[0]),
                            'name': parts[1],
                            'memory_used_mib': float(parts[2]),
                            'memory_total_mib': float(parts[3]),
                            'gpu_util_percent': float(parts[4]),
                            'mem_util_percent': float(parts[5]),
                            'power_draw_w': float(parts[6]),
                        })
            except Exception:
                pass
            self._stop.wait(self.interval)


def summarize_trace(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    if not rows:
        return {}
    util = np.asarray([r['gpu_util_percent'] for r in rows], dtype=np.float64)
    mem_used = np.asarray([r['memory_used_mib'] for r in rows], dtype=np.float64)
    power = np.asarray([r['power_draw_w'] for r in rows], dtype=np.float64)
    return {
        'gpu_util_mean_percent': float(np.mean(util)),
        'gpu_util_max_percent': float(np.max(util)),
        'memory_used_mean_gb': float(np.mean(mem_used) / 1024.0),
        'memory_used_max_gb': float(np.max(mem_used) / 1024.0),
        'power_draw_mean_w': float(np.mean(power)),
        'power_draw_max_w': float(np.max(power)),
        'trace_samples': int(len(rows)),
    }


def main() -> None:
    args = parse_args()
    cfg = LoraRunConfig(**{**asdict(LoraRunConfig()), **load_yaml(ROOT / args.config)})
    if args.max_samples is not None:
        cfg.max_samples = args.max_samples
    if args.num_workers is not None:
        cfg.num_workers = args.num_workers
    cfg.eval_every = 0
    cfg.save_every = 0
    set_seed(cfg.seed)

    output_dir = ensure_dir(ROOT / args.output_dir)
    model_path = ROOT / cfg.model_path
    dataset_root = ROOT / cfg.dataset_root
    manifest_path = dataset_root / cfg.manifest

    dtype = dtype_from_name(cfg.torch_dtype)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    hf_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
    action_tokenizer = ActionTokenizer(hf_config)
    dataset = ManifestActionDataset(
        dataset_root=dataset_root,
        manifest_path=manifest_path,
        action_tokenizer=action_tokenizer,
        action_key=cfg.action_key,
        prompt_template=cfg.prompt_template,
        max_samples=cfg.max_samples,
    )
    indices = list(range(len(dataset)))
    random.Random(cfg.seed).shuffle(indices)
    needed = min(len(indices), max(args.optimizer_steps * cfg.grad_accum_steps * cfg.batch_size + args.warmup_microbatches * cfg.batch_size + 8, 16))
    train_ds = Subset(dataset, indices[:needed])
    collator = OpenVLACollator(processor, max_length=cfg.max_length)
    loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=collator, num_workers=cfg.num_workers)

    model_load_start = time.perf_counter()
    model = AutoModelForVision2Seq.from_pretrained(
        model_path,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        local_files_only=True,
    )
    model.config.use_cache = False
    for param in model.parameters():
        param.requires_grad = False
    replaced = inject_lora(model, cfg.lora_targets, cfg.lora_rank, cfg.lora_alpha, cfg.lora_dropout)
    if cfg.init_adapter_path:
        adapter_state = torch.load(ROOT / cfg.init_adapter_path, map_location='cpu')
        model.load_state_dict(adapter_state, strict=False)
    model = model.to(device=device, dtype=dtype)
    model.train()
    model_load_s = time.perf_counter() - model_load_start

    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    optimizer.zero_grad(set_to_none=True)

    poller = GPUPoller(output_dir / 'gpu_trace.csv', args.poll_interval)
    microbatch_times: List[float] = []
    optimizer_step_times: List[float] = []
    losses: List[float] = []
    measured_microbatches = 0
    optimizer_steps = 0
    total_microbatches = 0
    total_samples = 0
    benchmark_start = None
    last_step_start = None
    poller.start()
    try:
        while optimizer_steps < args.optimizer_steps:
            for batch in loader:
                t0 = time.perf_counter()
                batch = move_batch_to_device(batch, device, dtype)
                outputs = model(
                    input_ids=batch['input_ids'],
                    attention_mask=batch['attention_mask'],
                    pixel_values=batch['pixel_values'],
                    labels=batch['labels'],
                    use_cache=False,
                )
                if not args.no_backward:
                    (outputs.loss / max(cfg.grad_accum_steps, 1)).backward()
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t1 = time.perf_counter()
                total_microbatches += 1
                if total_microbatches > args.warmup_microbatches:
                    if benchmark_start is None:
                        benchmark_start = time.perf_counter()
                        last_step_start = benchmark_start
                    microbatch_times.append(t1 - t0)
                    measured_microbatches += 1
                    total_samples += int(batch['input_ids'].shape[0])
                    losses.append(float(outputs.loss.item()))

                should_step = (total_microbatches % cfg.grad_accum_steps == 0)
                if should_step:
                    if not args.no_backward:
                        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), cfg.max_grad_norm)
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    if benchmark_start is not None and last_step_start is not None:
                        now = time.perf_counter()
                        optimizer_step_times.append(now - last_step_start)
                        last_step_start = now
                        optimizer_steps += 1
                    if optimizer_steps >= args.optimizer_steps:
                        break
            else:
                continue
            break
    finally:
        poller.stop()

    benchmark_end = time.perf_counter()
    wall_s = max(benchmark_end - benchmark_start, 1e-9) if benchmark_start is not None else 0.0
    trace_summary = summarize_trace(poller.rows)
    memory_allocated = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    memory_reserved = torch.cuda.max_memory_reserved() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    result = {
        'config': args.config,
        'output_dir': str(output_dir),
        'hardware': query_gpu_once(),
        'model_load_s': float(model_load_s),
        'dataset': {
            'dataset_root': str(dataset_root),
            'manifest': str(manifest_path),
            'num_loaded_samples': len(dataset),
            'num_benchmark_subset_samples': len(train_ds),
        },
        'training_shape': {
            'batch_size': cfg.batch_size,
            'grad_accum_steps': cfg.grad_accum_steps,
            'optimizer_steps': optimizer_steps,
            'measured_microbatches': measured_microbatches,
            'measured_samples': total_samples,
            'torch_dtype': cfg.torch_dtype,
            'lora_rank': cfg.lora_rank,
            'num_lora_modules': len(replaced),
            'no_backward': bool(args.no_backward),
        },
        'throughput': {
            'benchmark_wall_s': float(wall_s),
            'samples_per_s': float(total_samples / wall_s) if wall_s > 0 else 0.0,
            'microbatches_per_s': float(measured_microbatches / wall_s) if wall_s > 0 else 0.0,
            'optimizer_steps_per_s': float(optimizer_steps / wall_s) if wall_s > 0 else 0.0,
            'avg_microbatch_s': float(np.mean(microbatch_times)) if microbatch_times else 0.0,
            'p50_microbatch_s': float(np.percentile(microbatch_times, 50)) if microbatch_times else 0.0,
            'p90_microbatch_s': float(np.percentile(microbatch_times, 90)) if microbatch_times else 0.0,
            'avg_optimizer_step_s': float(np.mean(optimizer_step_times)) if optimizer_step_times else 0.0,
        },
        'gpu_runtime': {
            'torch_max_memory_allocated_gb': float(memory_allocated),
            'torch_max_memory_reserved_gb': float(memory_reserved),
            **trace_summary,
        },
        'loss': {
            'mean': float(np.mean(losses)) if losses else math.nan,
            'first': float(losses[0]) if losses else math.nan,
            'last': float(losses[-1]) if losses else math.nan,
        },
        'parameter_summary': trainable_parameter_summary(model),
    }
    write_json(output_dir / 'benchmark.json', result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
