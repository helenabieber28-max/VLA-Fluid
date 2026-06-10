from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import yaml

from envs.fluid_kitchen import FluidKitchenConfig, FluidKitchenSim, generate_expert_dataset, rollout
from models.visual_encoder import StateVisualEncoder
from utils.logger import ensure_dir, write_json


class FluidPolicyNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int):
        super().__init__()
        self.encoder = StateVisualEncoder(input_dim, hidden_dim)
        layers: List[nn.Module] = []
        for _ in range(max(1, num_layers - 1)):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.GELU()])
        layers.extend([nn.Linear(hidden_dim, 1), nn.Tanh()])
        self.head = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))


def load_yaml(path: Path) -> Dict:
    with path.open('r', encoding='utf-8') as f:
        return yaml.safe_load(f) or {}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_dataset(env_cfg: FluidKitchenConfig, train_cfg: Dict, output_dir: Path) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
    dataset_path = output_dir / 'expert_dataset.npz'
    if dataset_path.exists():
        data = np.load(dataset_path)
        observations = data['observations']
        actions = data['actions']
        episode_metrics = data['episode_metrics']
    else:
        data = generate_expert_dataset(env_cfg, int(train_cfg['dataset_episodes']), int(train_cfg['seed']))
        observations = data['observations']
        actions = data['actions']
        episode_metrics = data['episode_metrics']
        np.savez_compressed(
            dataset_path,
            observations=observations,
            actions=actions,
            episode_metrics=episode_metrics,
        )
    stats = {
        'num_samples': int(observations.shape[0]),
        'num_episodes': int(episode_metrics.shape[0]),
        'expert_success_rate': float(episode_metrics[:, 0].mean()),
        'expert_spill_rate': float(episode_metrics[:, 1].mean()),
        'expert_mean_fill_error': float(episode_metrics[:, 2].mean()),
    }
    return torch.from_numpy(observations).float(), torch.from_numpy(actions).float(), stats


def train_policy(x: torch.Tensor, y: torch.Tensor, train_cfg: Dict, output_dir: Path) -> Tuple[FluidPolicyNet, List[Dict[str, float]]]:
    seed = int(train_cfg['seed'])
    generator = torch.Generator().manual_seed(seed)
    n = x.shape[0]
    permutation = torch.randperm(n, generator=generator)
    split = int(n * float(train_cfg['train_split']))
    train_idx = permutation[:split]
    val_idx = permutation[split:]
    train_ds = TensorDataset(x[train_idx], y[train_idx])
    val_ds = TensorDataset(x[val_idx], y[val_idx])
    train_loader = DataLoader(train_ds, batch_size=int(train_cfg['batch_size']), shuffle=True, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=int(train_cfg['batch_size']), shuffle=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = FluidPolicyNet(x.shape[1], int(train_cfg['hidden_dim']), int(train_cfg['num_layers'])).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg['learning_rate']),
        weight_decay=float(train_cfg['weight_decay']),
    )
    loss_fn = nn.MSELoss()
    history: List[Dict[str, float]] = []

    for epoch in range(1, int(train_cfg['epochs']) + 1):
        model.train()
        total = 0.0
        count = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.item()) * xb.shape[0]
            count += xb.shape[0]
        train_loss = total / max(count, 1)

        model.eval()
        val_total = 0.0
        val_count = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                pred = model(xb)
                loss = loss_fn(pred, yb)
                val_total += float(loss.item()) * xb.shape[0]
                val_count += xb.shape[0]
        val_loss = val_total / max(val_count, 1)
        history.append({'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss})
        print(f'epoch={epoch:03d} train_loss={train_loss:.6f} val_loss={val_loss:.6f}')

    torch.save({'model_state_dict': model.state_dict(), 'train_cfg': train_cfg}, output_dir / 'fluid_policy.pt')
    return model, history


def evaluate_policy(env_cfg: FluidKitchenConfig, model: FluidPolicyNet, episodes: int, seed: int) -> Dict[str, Dict[str, float]]:
    device = next(model.parameters()).device
    model.eval()

    def learned_policy(obs: np.ndarray, env: FluidKitchenSim) -> float:
        with torch.no_grad():
            x = torch.from_numpy(obs).float().unsqueeze(0).to(device)
            return float(model(x).cpu().numpy()[0, 0])

    policies = {
        'learned_vla_fluid': learned_policy,
        'fixed_rate_baseline': lambda obs, env: env.baseline_action(),
        'expert_upper_bound': lambda obs, env: env.expert_action(),
    }
    results: Dict[str, Dict[str, float]] = {}
    for name, policy in policies.items():
        env = FluidKitchenSim(env_cfg, seed=seed + len(name))
        rows = [rollout(env, policy) for _ in range(episodes)]
        results[name] = {
            'success_rate': float(np.mean([r['success'] for r in rows])),
            'spill_rate': float(np.mean([r['spilled'] for r in rows])),
            'mean_fill_error': float(np.mean([r['fill_error'] for r in rows])),
            'mean_peak_slosh': float(np.mean([r['peak_slosh'] for r in rows])),
            'mean_final_fill': float(np.mean([r['final_fill'] for r in rows])),
        }
    return results


def plot_history(history: List[Dict[str, float]], output_dir: Path) -> None:
    epochs = [h['epoch'] for h in history]
    plt.figure(figsize=(7, 4))
    plt.plot(epochs, [h['train_loss'] for h in history], label='train')
    plt.plot(epochs, [h['val_loss'] for h in history], label='val')
    plt.xlabel('epoch')
    plt.ylabel('MSE action loss')
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / 'loss_curve.png', dpi=160)
    plt.close()


def plot_eval(results: Dict[str, Dict[str, float]], output_dir: Path) -> None:
    names = list(results.keys())
    success = [results[n]['success_rate'] for n in names]
    spill = [results[n]['spill_rate'] for n in names]
    x = np.arange(len(names))
    width = 0.35
    plt.figure(figsize=(8, 4))
    plt.bar(x - width / 2, success, width, label='success')
    plt.bar(x + width / 2, spill, width, label='spill')
    plt.xticks(x, names, rotation=12, ha='right')
    plt.ylim(0, 1)
    plt.ylabel('rate')
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / 'policy_eval_bars.png', dpi=160)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--env-config', default='configs/env_fluid.yaml')
    parser.add_argument('--train-config', default='configs/train_vla.yaml')
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    env_cfg_raw = load_yaml(root / args.env_config)
    train_cfg = load_yaml(root / args.train_config)
    output_dir = ensure_dir(root / train_cfg['output_dir'])
    set_seed(int(train_cfg['seed']))

    env_cfg = FluidKitchenConfig.from_dict(env_cfg_raw)
    x, y, dataset_stats = make_dataset(env_cfg, train_cfg, output_dir)
    model, history = train_policy(x, y, train_cfg, output_dir)
    eval_results = evaluate_policy(env_cfg, model, int(train_cfg['eval_episodes']), int(train_cfg['seed']) + 1000)

    metrics = {
        'dataset': dataset_stats,
        'training': {'final_train_loss': history[-1]['train_loss'], 'final_val_loss': history[-1]['val_loss']},
        'evaluation': eval_results,
    }
    write_json(output_dir / 'metrics.json', metrics)
    write_json(output_dir / 'train_history.json', {'history': history})
    plot_history(history, output_dir)
    plot_eval(eval_results, output_dir)
    print(json.dumps(metrics, indent=2, sort_keys=True))
    print(f'Artifacts written to: {output_dir}')


if __name__ == '__main__':
    main()
