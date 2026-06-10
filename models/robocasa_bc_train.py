from __future__ import annotations

import argparse
import csv
import json
import os
import random
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler

ROOT = Path(__file__).resolve().parents[1]
ZICHEN_ROOT = ROOT.parents[2]
GIFT_WAM_SRC = ZICHEN_ROOT / 'CoRL2026' / 'GIFT-WAM' / 'src'
for path in [GIFT_WAM_SRC, ZICHEN_ROOT / 'sim' / 'robocasa', ZICHEN_ROOT / 'sim' / 'robosuite']:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from giftwam.data_collection.robocasa_source import RoboCasaLeRobotSource  # noqa: E402


@dataclass
class BCConfig:
    source_root: str = str(ZICHEN_ROOT / 'sim/robocasa/datasets/v1.0/pretrain/atomic/PickPlaceCabinetToCounter/20250819/lerobot')
    output_dir: str = 'outputs/robocasa_stage2/bc_pickplace_cab2counter'
    val_episodes: int = 10
    max_train_episodes: int = 96
    batch_size: int = 512
    epochs: int = 80
    lr: float = 3e-4
    weight_decay: float = 1e-4
    hidden_dim: int = 256
    num_layers: int = 3
    dropout: float = 0.05
    num_workers: int = 2
    seed: int = 7
    poll_interval: float = 0.5


class GPUPoller:
    def __init__(self, output_csv: Path, interval: float, enabled: bool):
        self.output_csv = output_csv
        self.interval = float(interval)
        self.enabled = bool(enabled)
        self.rows: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        if self.enabled:
            self._thread.start()

    def stop(self) -> None:
        if not self.enabled:
            return
        self._stop.set()
        self._thread.join(timeout=5.0)
        if not self.rows:
            return
        self.output_csv.parent.mkdir(parents=True, exist_ok=True)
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


def parse_args() -> argparse.Namespace:
    cfg = BCConfig()
    parser = argparse.ArgumentParser(description='Train a single-task RoboCasa behavior-cloning policy on LeRobot state/action data.')
    for key, value in asdict(cfg).items():
        arg = '--' + key.replace('_', '-')
        if isinstance(value, bool):
            parser.add_argument(arg, action='store_true', default=value)
        else:
            parser.add_argument(arg, type=type(value), default=value)
    return parser.parse_args()


def ddp_info() -> tuple[bool, int, int, int]:
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    enabled = world_size > 1
    if enabled and not dist.is_initialized():
        dist.init_process_group(backend='nccl')
    return enabled, world_size, rank, local_rank


def set_seed(seed: int, rank: int) -> None:
    value = int(seed) + int(rank)
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)


def load_arrays(source_root: Path, val_episodes: int, max_train_episodes: int | None) -> dict[str, Any]:
    source = RoboCasaLeRobotSource(source_root)
    episodes = source.episode_indices()
    if len(episodes) <= int(val_episodes):
        raise ValueError(f'Need more episodes than val_episodes={val_episodes}; got {len(episodes)}')
    train_eps = episodes[:-int(val_episodes)]
    if max_train_episodes is not None and int(max_train_episodes) > 0:
        train_eps = train_eps[: int(max_train_episodes)]
    val_eps = episodes[-int(val_episodes):]

    def load_split(eps: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        states, actions, ep_ids = [], [], []
        for ep in eps:
            item = source.load_episode(ep)
            states.append(np.stack(item.table['observation.state'].to_list()).astype(np.float32))
            actions.append(np.stack(item.table['action'].to_list()).astype(np.float32))
            ep_ids.append(np.full((len(item.table),), int(ep), dtype=np.int64))
        return np.concatenate(states), np.concatenate(actions), np.concatenate(ep_ids)

    x_train, y_train, ep_train = load_split(train_eps)
    x_val, y_val, ep_val = load_split(val_eps)
    x_mean = x_train.mean(axis=0).astype(np.float32)
    x_std = x_train.std(axis=0).astype(np.float32)
    x_std = np.maximum(x_std, 1e-6)
    y_mean = y_train.mean(axis=0).astype(np.float32)
    y_std = y_train.std(axis=0).astype(np.float32)
    y_std = np.maximum(y_std, 1e-6)
    return {
        'source': source,
        'train_eps': train_eps,
        'val_eps': val_eps,
        'x_train': x_train,
        'y_train': y_train,
        'ep_train': ep_train,
        'x_val': x_val,
        'y_val': y_val,
        'ep_val': ep_val,
        'x_mean': x_mean,
        'x_std': x_std,
        'y_mean': y_mean,
        'y_std': y_std,
    }


class StateActionDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, x_mean: np.ndarray, x_std: np.ndarray, y_mean: np.ndarray, y_std: np.ndarray):
        self.x = ((x - x_mean) / x_std).astype(np.float32)
        self.y = ((y - y_mean) / y_std).astype(np.float32)
        self.y_raw = y.astype(np.float32)

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int):
        return torch.from_numpy(self.x[idx]), torch.from_numpy(self.y[idx]), torch.from_numpy(self.y_raw[idx])


class BCPolicy(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int, num_layers: int, dropout: float):
        super().__init__()
        layers: list[nn.Module] = []
        dim = state_dim
        for _ in range(int(num_layers)):
            layers.extend([nn.Linear(dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Dropout(float(dropout))])
            dim = hidden_dim
        layers.append(nn.Linear(dim, action_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, y_mean: torch.Tensor, y_std: torch.Tensor) -> dict[str, float]:
    model.eval()
    losses, maes, mses, n = [], [], [], 0
    loss_fn = nn.MSELoss(reduction='sum')
    with torch.no_grad():
        for x, y, y_raw in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            y_raw = y_raw.to(device, non_blocking=True)
            pred_norm = model(x)
            loss = loss_fn(pred_norm, y)
            pred_raw = torch.clamp(pred_norm * y_std + y_mean, -1.0, 1.0)
            batch = int(x.shape[0])
            losses.append(float(loss.item()))
            maes.append(float(torch.sum(torch.abs(pred_raw - y_raw)).item()))
            mses.append(float(torch.sum((pred_raw - y_raw) ** 2).item()))
            n += batch
    denom = max(n, 1)
    action_dim = int(y_mean.numel())
    return {
        'loss': float(sum(losses) / (denom * action_dim)),
        'action_mae': float(sum(maes) / (denom * action_dim)),
        'action_mse': float(sum(mses) / (denom * action_dim)),
    }


def summarize_gpu_trace(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    util, mem, power = [], [], []
    with path.open('r', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            util.append(float(row['gpu_util_percent']))
            mem.append(float(row['memory_used_mib']) / 1024.0)
            power.append(float(row['power_draw_w']))
    if not util:
        return {}
    return {
        'gpu_util_mean_percent': float(np.mean(util)),
        'gpu_util_max_percent': float(np.max(util)),
        'memory_used_max_gb': float(np.max(mem)),
        'power_draw_mean_w': float(np.mean(power)),
        'trace_samples': int(len(util)),
    }


def plot_history(history: list[dict[str, float]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    epochs = [row['epoch'] for row in history]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    axes[0].plot(epochs, [row['train_loss'] for row in history], label='train')
    axes[0].plot(epochs, [row['val_loss'] for row in history], label='val')
    axes[0].set_title('MSE loss')
    axes[0].legend()
    axes[1].plot(epochs, [row['val_action_mae'] for row in history])
    axes[1].set_title('Val action MAE')
    axes[2].plot(epochs, [row['samples_per_s'] for row in history])
    axes[2].set_title('Samples / s')
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.set_xlabel('epoch')
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_gpu_trace(trace_path: Path, output: Path) -> None:
    if not trace_path.exists():
        return
    rows: list[dict[str, Any]] = []
    with trace_path.open('r', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            rows.append(row)
    if not rows:
        return
    t0 = min(float(row['timestamp']) for row in rows)
    gpu_ids = sorted({int(row['index']) for row in rows})
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for gpu_id in gpu_ids:
        gpu_rows = [row for row in rows if int(row['index']) == gpu_id]
        xs = [float(row['timestamp']) - t0 for row in gpu_rows]
        util = [float(row['gpu_util_percent']) for row in gpu_rows]
        mem = [float(row['memory_used_mib']) / 1024.0 for row in gpu_rows]
        name = gpu_rows[0].get('name', f'GPU {gpu_id}')
        label = f'{gpu_id}: {name}'
        axes[0].plot(xs, util, label=label)
        axes[1].plot(xs, mem, label=label)
    axes[0].set_ylabel('GPU util (%)')
    axes[1].set_ylabel('Memory used (GB)')
    axes[1].set_xlabel('time (s)')
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle('RoboCasa BC training GPU trace')
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    ddp_enabled, world_size, rank, local_rank = ddp_info()
    set_seed(args.seed, rank)
    device = torch.device(f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu')
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    output_dir = ROOT / args.output_dir
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
    if ddp_enabled:
        dist.barrier()

    arrays = load_arrays(Path(args.source_root), args.val_episodes, args.max_train_episodes)
    train_ds = StateActionDataset(arrays['x_train'], arrays['y_train'], arrays['x_mean'], arrays['x_std'], arrays['y_mean'], arrays['y_std'])
    val_ds = StateActionDataset(arrays['x_val'], arrays['y_val'], arrays['x_mean'], arrays['x_std'], arrays['y_mean'], arrays['y_std'])
    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True) if ddp_enabled else None
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=(train_sampler is None), sampler=train_sampler, num_workers=args.num_workers, pin_memory=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    state_dim = int(arrays['x_train'].shape[1])
    action_dim = int(arrays['y_train'].shape[1])
    model = BCPolicy(state_dim, action_dim, args.hidden_dim, args.num_layers, args.dropout).to(device)
    wrapped = DDP(model, device_ids=[local_rank]) if ddp_enabled and torch.cuda.is_available() else model
    opt = torch.optim.AdamW(wrapped.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.MSELoss()
    y_mean_t = torch.from_numpy(arrays['y_mean']).to(device)
    y_std_t = torch.from_numpy(arrays['y_std']).to(device)

    poller = GPUPoller(output_dir / 'gpu_trace.csv', args.poll_interval, enabled=(rank == 0))
    if rank == 0:
        poller.start()
    history: list[dict[str, float]] = []
    total_samples = 0
    train_start = time.perf_counter()
    try:
        for epoch in range(1, int(args.epochs) + 1):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            wrapped.train()
            epoch_loss = 0.0
            epoch_samples = 0
            epoch_start = time.perf_counter()
            for x, y, _ in train_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                pred = wrapped(x)
                loss = loss_fn(pred, y)
                loss.backward()
                opt.step()
                batch = int(x.shape[0])
                epoch_loss += float(loss.item()) * batch
                epoch_samples += batch
            total_samples += epoch_samples * world_size if ddp_enabled else epoch_samples
            epoch_sec = max(time.perf_counter() - epoch_start, 1e-9)

            if rank == 0:
                val_metrics = evaluate(model, val_loader, device, y_mean_t, y_std_t)
                row = {
                    'epoch': float(epoch),
                    'train_loss': float(epoch_loss / max(epoch_samples, 1)),
                    'val_loss': val_metrics['loss'],
                    'val_action_mae': val_metrics['action_mae'],
                    'val_action_mse': val_metrics['action_mse'],
                    'samples_per_s': float((epoch_samples * world_size if ddp_enabled else epoch_samples) / epoch_sec),
                    'epoch_sec': float(epoch_sec),
                }
                history.append(row)
                print(json.dumps(row, sort_keys=True), flush=True)
    finally:
        if rank == 0:
            poller.stop()

    if rank == 0:
        elapsed = max(time.perf_counter() - train_start, 1e-9)
        final_metrics = evaluate(model, val_loader, device, y_mean_t, y_std_t)
        checkpoint = {
            'model_state_dict': model.state_dict(),
            'config': vars(args),
            'state_dim': state_dim,
            'action_dim': action_dim,
            'x_mean': arrays['x_mean'],
            'x_std': arrays['x_std'],
            'y_mean': arrays['y_mean'],
            'y_std': arrays['y_std'],
            'train_episodes': arrays['train_eps'],
            'val_episodes': arrays['val_eps'],
        }
        torch.save(checkpoint, output_dir / 'bc_policy.pt')
        (output_dir / 'history.jsonl').write_text('\n'.join(json.dumps(row, sort_keys=True) for row in history) + '\n', encoding='utf-8')
        plot_history(history, output_dir / 'training_curve.png')
        plot_gpu_trace(output_dir / 'gpu_trace.csv', output_dir / 'gpu_trace.png')
        benchmark = {
            'task': 'PickPlaceCabinetToCounter',
            'source_root': str(Path(args.source_root)),
            'train_samples': int(len(train_ds)),
            'val_samples': int(len(val_ds)),
            'train_episodes': [int(x) for x in arrays['train_eps']],
            'val_episodes': [int(x) for x in arrays['val_eps']],
            'distributed': {'enabled': ddp_enabled, 'world_size': int(world_size), 'per_gpu_batch_size': int(args.batch_size), 'global_batch_size': int(args.batch_size * world_size)},
            'throughput': {'samples_per_s': float(total_samples / elapsed), 'epochs_per_s': float(args.epochs / elapsed), 'elapsed_sec': float(elapsed)},
            'final_eval': final_metrics,
            'gpu_runtime': summarize_gpu_trace(output_dir / 'gpu_trace.csv'),
            'artifacts': {'checkpoint': str(output_dir / 'bc_policy.pt'), 'curve': str(output_dir / 'training_curve.png'), 'gpu_trace': str(output_dir / 'gpu_trace.csv'), 'gpu_trace_plot': str(output_dir / 'gpu_trace.png')},
        }
        (output_dir / 'benchmark.json').write_text(json.dumps(benchmark, indent=2, sort_keys=True), encoding='utf-8')
        print(json.dumps(benchmark, indent=2, sort_keys=True))

    if ddp_enabled:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
