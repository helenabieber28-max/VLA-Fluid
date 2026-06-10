from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from transformers import AutoConfig, AutoModelForVision2Seq, AutoProcessor
import yaml

from utils.logger import ensure_dir, write_json

IGNORE_INDEX = -100
DEFAULT_EMPTY_TOKEN_ID = 29871


@dataclass
class LoraRunConfig:
    model_path: str = 'checkpoints/openvla-7b'
    dataset_root: str = 'data/genesis_3d_demos_h200'
    manifest: str = 'manifest.jsonl'
    output_dir: str = 'outputs/openvla_lora_fluid'
    seed: int = 42
    max_samples: int | None = None
    train_split: float = 0.9
    split_mode: str = 'timestep'
    episode_holdout_ratio: float = 0.1
    batch_size: int = 1
    grad_accum_steps: int = 8
    epochs: int = 1
    max_steps: int | None = None
    learning_rate: float = 2.0e-4
    weight_decay: float = 0.0
    warmup_ratio: float = 0.03
    max_grad_norm: float = 1.0
    num_workers: int = 2
    log_every: int = 10
    eval_every: int = 100
    save_every: int = 200
    max_eval_batches: int = 64
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.05
    lora_targets: Sequence[str] = ('q_proj', 'v_proj')
    max_length: int = 128
    action_key: str = 'normalized_angular_velocity'
    prompt_template: str = 'In: What action should the robot take to {instruction}?\nOut:'
    torch_dtype: str = 'bfloat16'
    gradient_checkpointing: bool = True
    action_token_only_loss: bool = True
    init_adapter_path: str | None = None


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open('r', encoding='utf-8') as f:
        return yaml.safe_load(f) or {}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class LoraLinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float):
        super().__init__()
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / max(self.rank, 1)
        self.dropout = nn.Dropout(float(dropout)) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty(self.rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        for p in self.base.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_mid = F.linear(self.dropout(x), self.lora_A)
        lora_out = F.linear(lora_mid, self.lora_B) * self.scaling
        return base_out + lora_out


def _get_parent_module(model: nn.Module, module_name: str) -> tuple[nn.Module, str]:
    parts = module_name.split('.')
    parent = model
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def inject_lora(model: nn.Module, targets: Sequence[str], rank: int, alpha: float, dropout: float) -> List[str]:
    target_suffixes = tuple(targets)
    replaced: List[str] = []
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if not name.endswith(target_suffixes):
            continue
        parent, child_name = _get_parent_module(model, name)
        setattr(parent, child_name, LoraLinear(module, rank=rank, alpha=alpha, dropout=dropout))
        replaced.append(name)
    if not replaced:
        raise RuntimeError(f'No Linear modules matched LoRA targets: {targets}')
    return replaced


def trainable_parameter_summary(model: nn.Module) -> Dict[str, int | float]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        'total_parameters': int(total),
        'trainable_parameters': int(trainable),
        'trainable_fraction': float(trainable / max(total, 1)),
    }


class ActionTokenizer:
    def __init__(self, config: Any):
        self.bins = np.linspace(-1.0, 1.0, int(config.n_action_bins))
        self.bin_centers = (self.bins[:-1] + self.bins[1:]) / 2.0
        self.vocab_size = int(config.text_config.vocab_size) - int(config.pad_to_multiple_of)
        self.action_token_ids = np.asarray(
            [self.vocab_size - (idx + 1) for idx in range(len(self.bin_centers))],
            dtype=np.int64,
        )

    def action_to_token(self, action: float) -> int:
        action = float(np.clip(action, -1.0, 1.0))
        idx = int(np.argmin(np.abs(self.bin_centers - action)))
        return int(self.vocab_size - (idx + 1))

    def token_to_action(self, token_id: int) -> float:
        idx = int(np.clip(self.vocab_size - int(token_id) - 1, 0, len(self.bin_centers) - 1))
        return float(self.bin_centers[idx])


class ManifestActionDataset(Dataset):
    def __init__(
        self,
        dataset_root: Path,
        manifest_path: Path,
        action_tokenizer: ActionTokenizer,
        action_key: str,
        prompt_template: str,
        max_samples: int | None = None,
    ):
        self.dataset_root = dataset_root
        self.action_tokenizer = action_tokenizer
        self.action_key = action_key
        self.prompt_template = prompt_template
        self.records: List[Dict[str, Any]] = []
        with manifest_path.open('r', encoding='utf-8') as f:
            for line in f:
                row = json.loads(line)
                if not row.get('image'):
                    continue
                image_path = dataset_root / row['image']
                if not image_path.exists():
                    continue
                self.records.append(row)
                if max_samples is not None and len(self.records) >= max_samples:
                    break
        if not self.records:
            raise ValueError(f'No usable image/action records found in {manifest_path}')

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.records[idx]
        action = float(row['action'][self.action_key])
        instruction = row['instruction']
        prompt_values = dict(row)
        prompt_values['instruction'] = instruction
        prompt = self.prompt_template.format(**prompt_values)
        return {
            'image_path': str(self.dataset_root / row['image']),
            'prompt': prompt,
            'action': action,
            'action_token': self.action_tokenizer.action_to_token(action),
            'demo_id': row.get('demo_id'),
            'step': row.get('step'),
        }


class OpenVLACollator:
    def __init__(self, processor: Any, max_length: int, empty_token_id: int = DEFAULT_EMPTY_TOKEN_ID):
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.max_length = int(max_length)
        self.empty_token_id = int(empty_token_id)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

    def _tokenize_one(self, prompt: str, action_token: int) -> tuple[List[int], List[int]]:
        ids = self.tokenizer(prompt, add_special_tokens=True, truncation=True, max_length=self.max_length - 2).input_ids
        if ids[-1] != self.empty_token_id:
            ids.append(self.empty_token_id)
        ids.append(int(action_token))
        labels = [IGNORE_INDEX] * (len(ids) - 1) + [int(action_token)]
        return ids, labels

    def __call__(self, batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        images = [Image.open(item['image_path']).convert('RGB') for item in batch]
        pixel_values = self.processor.image_processor(images, return_tensors='pt')['pixel_values']
        sequences, labels = zip(*(self._tokenize_one(item['prompt'], item['action_token']) for item in batch))
        max_len = max(len(x) for x in sequences)
        pad_id = int(self.tokenizer.pad_token_id)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        label_tensor = torch.full((len(batch), max_len), IGNORE_INDEX, dtype=torch.long)
        action_positions = torch.empty(len(batch), dtype=torch.long)
        for i, (ids, lbl) in enumerate(zip(sequences, labels)):
            n = len(ids)
            input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
            attention_mask[i, :n] = 1
            label_tensor[i, :n] = torch.tensor(lbl, dtype=torch.long)
            action_positions[i] = n - 1
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'pixel_values': pixel_values,
            'labels': label_tensor,
            'action_positions': action_positions,
            'action_tokens': torch.tensor([item['action_token'] for item in batch], dtype=torch.long),
            'actions': torch.tensor([item['action'] for item in batch], dtype=torch.float32),
            'meta': [{'demo_id': item['demo_id'], 'step': item['step']} for item in batch],
        }


def split_dataset(
    dataset: ManifestActionDataset,
    train_split: float,
    seed: int,
    split_mode: str = 'timestep',
    episode_holdout_ratio: float = 0.1,
) -> tuple[Subset, Subset, Dict[str, Any]]:
    rng = random.Random(seed)
    if split_mode == 'episode':
        demo_ids = sorted({str(row.get('demo_id')) for row in dataset.records})
        rng.shuffle(demo_ids)
        holdout_count = max(1, int(len(demo_ids) * episode_holdout_ratio))
        val_demo_ids = set(demo_ids[:holdout_count])
        train_idx = [idx for idx, row in enumerate(dataset.records) if str(row.get('demo_id')) not in val_demo_ids]
        val_idx = [idx for idx, row in enumerate(dataset.records) if str(row.get('demo_id')) in val_demo_ids]
        if not train_idx or not val_idx:
            raise ValueError('Episode split produced an empty train or validation set.')
        return Subset(dataset, train_idx), Subset(dataset, val_idx), {
            'split_mode': split_mode,
            'num_val_demos': len(val_demo_ids),
            'val_demo_ids_preview': sorted(val_demo_ids)[:12],
        }

    if split_mode != 'timestep':
        raise ValueError(f'Unsupported split_mode: {split_mode}')
    n = len(dataset)
    indices = list(range(n))
    rng.shuffle(indices)
    split = max(1, min(n - 1, int(n * train_split))) if n > 1 else n
    train_idx = indices[:split]
    val_idx = indices[split:] if split < n else indices[:]
    return Subset(dataset, train_idx), Subset(dataset, val_idx), {'split_mode': split_mode}


def move_batch_to_device(batch: Dict[str, Any], device: torch.device, dtype: torch.dtype) -> Dict[str, Any]:
    moved = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            if key == 'pixel_values':
                moved[key] = value.to(device=device, dtype=dtype)
            else:
                moved[key] = value.to(device=device)
        else:
            moved[key] = value
    return moved


def compute_action_metrics(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    action_positions: torch.Tensor,
    action_tokens: torch.Tensor,
    actions: torch.Tensor,
    action_tokenizer: ActionTokenizer,
) -> Dict[str, float]:
    valid_token_ids = torch.tensor(action_tokenizer.action_token_ids, device=logits.device, dtype=torch.long)
    patch_offset = logits.shape[1] - input_ids.shape[1]
    pred_tokens = []
    for i in range(logits.shape[0]):
        # Language token at action_positions[i] is shifted right by the inserted visual patch tokens.
        # Causal logits at the previous multimodal position predict the action token.
        pos = max(int(action_positions[i].item()) + patch_offset - 1, 0)
        action_logits = logits[i, pos].index_select(dim=0, index=valid_token_ids)
        pred_tokens.append(int(valid_token_ids[int(torch.argmax(action_logits).item())].item()))
    pred_actions = torch.tensor([action_tokenizer.token_to_action(t) for t in pred_tokens], device=actions.device)
    return {
        'token_accuracy': float((torch.tensor(pred_tokens, device=action_tokens.device) == action_tokens).float().mean().item()),
        'action_mae': float(torch.mean(torch.abs(pred_actions - actions)).item()),
        'action_mse': float(torch.mean((pred_actions - actions) ** 2).item()),
    }


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, dtype: torch.dtype, action_tokenizer: ActionTokenizer, max_batches: int) -> Dict[str, float]:
    model.eval()
    losses: List[float] = []
    token_accs: List[float] = []
    maes: List[float] = []
    mses: List[float] = []
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            if batch_idx >= max_batches:
                break
            batch = move_batch_to_device(batch, device, dtype)
            outputs = model(
                input_ids=batch['input_ids'],
                attention_mask=batch['attention_mask'],
                pixel_values=batch['pixel_values'],
                labels=batch['labels'],
                use_cache=False,
            )
            metrics = compute_action_metrics(outputs.logits, batch['input_ids'], batch['action_positions'], batch['action_tokens'], batch['actions'], action_tokenizer)
            losses.append(float(outputs.loss.item()))
            token_accs.append(metrics['token_accuracy'])
            maes.append(metrics['action_mae'])
            mses.append(metrics['action_mse'])
    model.train()
    return {
        'loss': float(np.mean(losses)) if losses else float('nan'),
        'token_accuracy': float(np.mean(token_accs)) if token_accs else float('nan'),
        'action_mae': float(np.mean(maes)) if maes else float('nan'),
        'action_mse': float(np.mean(mses)) if mses else float('nan'),
    }


def lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {name: param.detach().cpu() for name, param in model.named_parameters() if 'lora_' in name}


def save_checkpoint(model: nn.Module, output_dir: Path, cfg: LoraRunConfig, step: int, replaced_modules: Sequence[str], metrics: Dict[str, Any] | None = None) -> None:
    ckpt_dir = ensure_dir(output_dir / f'checkpoint_step_{step:06d}')
    torch.save(lora_state_dict(model), ckpt_dir / 'manual_lora_adapter.pt')
    write_json(ckpt_dir / 'adapter_config.json', {
        'step': step,
        'run_config': asdict(cfg),
        'replaced_modules': list(replaced_modules),
        'metrics': metrics or {},
        'format': 'manual_lora_linear_state_dict',
    })


def plot_history(history: List[Dict[str, float]], output_dir: Path) -> None:
    if not history:
        return
    steps = [h['step'] for h in history if 'train_loss' in h]
    losses = [h['train_loss'] for h in history if 'train_loss' in h]
    if steps:
        plt.figure(figsize=(7, 4))
        plt.plot(steps, losses, label='train')
        eval_steps = [h['step'] for h in history if 'eval_loss' in h]
        eval_losses = [h['eval_loss'] for h in history if 'eval_loss' in h]
        if eval_steps:
            plt.plot(eval_steps, eval_losses, label='eval')
        plt.xlabel('optimizer step')
        plt.ylabel('action token loss')
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / 'loss_curve.png', dpi=160)
        plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Manual LoRA fine-tuning for OpenVLA on Genesis timestep manifest data.')
    parser.add_argument('--config', default='configs/train_openvla_lora.yaml')
    parser.add_argument('--max-samples', type=int, default=None)
    parser.add_argument('--max-steps', type=int, default=None)
    parser.add_argument('--dry-run', action='store_true', help='Load data/processor and print one batch without loading the 7B model.')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    cfg_dict = load_yaml(root / args.config)
    cfg = LoraRunConfig(**{**asdict(LoraRunConfig()), **cfg_dict})
    if args.max_samples is not None:
        cfg.max_samples = args.max_samples
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps
    set_seed(cfg.seed)

    output_dir = ensure_dir(root / cfg.output_dir)
    model_path = root / cfg.model_path
    dataset_root = root / cfg.dataset_root
    manifest_path = dataset_root / cfg.manifest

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
    train_ds, val_ds, split_summary = split_dataset(
        dataset,
        cfg.train_split,
        cfg.seed,
        split_mode=cfg.split_mode,
        episode_holdout_ratio=cfg.episode_holdout_ratio,
    )
    collator = OpenVLACollator(processor, max_length=cfg.max_length)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=collator, num_workers=cfg.num_workers)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, collate_fn=collator, num_workers=cfg.num_workers)

    data_summary = {
        'dataset_root': str(dataset_root),
        'manifest_path': str(manifest_path),
        'num_samples': len(dataset),
        'num_train': len(train_ds),
        'num_val': len(val_ds),
        'split': split_summary,
        'first_record': dataset[0],
    }
    write_json(output_dir / 'data_summary.json', data_summary)

    first_batch = next(iter(train_loader))
    batch_summary = {
        'input_ids_shape': list(first_batch['input_ids'].shape),
        'pixel_values_shape': list(first_batch['pixel_values'].shape),
        'labels_shape': list(first_batch['labels'].shape),
        'first_action': float(first_batch['actions'][0].item()),
        'first_action_token': int(first_batch['action_tokens'][0].item()),
    }
    write_json(output_dir / 'batch_smoke.json', batch_summary)
    if args.dry_run:
        print(json.dumps({'data': data_summary, 'batch': batch_summary}, indent=2, sort_keys=True))
        return

    if cfg.torch_dtype == 'bfloat16':
        dtype = torch.bfloat16
    elif cfg.torch_dtype == 'float16':
        dtype = torch.float16
    else:
        dtype = torch.float32
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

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
    replaced_modules = inject_lora(model, cfg.lora_targets, cfg.lora_rank, cfg.lora_alpha, cfg.lora_dropout)
    if cfg.init_adapter_path:
        adapter_path = root / cfg.init_adapter_path
        adapter_state = torch.load(adapter_path, map_location='cpu')
        model.load_state_dict(adapter_state, strict=False)
    model = model.to(device=device, dtype=dtype)
    if cfg.gradient_checkpointing and hasattr(model, 'gradient_checkpointing_enable'):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        except TypeError:
            model.gradient_checkpointing_enable()
        except Exception:
            pass
    model.train()

    param_summary = trainable_parameter_summary(model)
    write_json(output_dir / 'model_summary.json', {
        **param_summary,
        'lora_targets': list(cfg.lora_targets),
        'num_replaced_modules': len(replaced_modules),
        'replaced_modules_preview': list(replaced_modules[:20]),
    })

    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    total_batches = len(train_loader) * cfg.epochs
    max_optimizer_steps = math.ceil(total_batches / max(cfg.grad_accum_steps, 1))
    if cfg.max_steps is not None:
        max_optimizer_steps = min(max_optimizer_steps, cfg.max_steps)
    warmup_steps = int(max_optimizer_steps * cfg.warmup_ratio)

    def lr_for_step(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return cfg.learning_rate * float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(max_optimizer_steps - warmup_steps, 1)
        return cfg.learning_rate * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    history: List[Dict[str, float]] = []
    global_step = 0
    running_loss = 0.0
    running_count = 0
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(cfg.epochs):
        for batch_idx, batch in enumerate(train_loader):
            batch = move_batch_to_device(batch, device, dtype)
            outputs = model(
                input_ids=batch['input_ids'],
                attention_mask=batch['attention_mask'],
                pixel_values=batch['pixel_values'],
                labels=batch['labels'],
                use_cache=False,
            )
            loss = outputs.loss / max(cfg.grad_accum_steps, 1)
            loss.backward()
            running_loss += float(outputs.loss.item())
            running_count += 1

            should_step = ((batch_idx + 1) % cfg.grad_accum_steps == 0) or (batch_idx + 1 == len(train_loader))
            if not should_step:
                continue
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), cfg.max_grad_norm)
            lr = lr_for_step(global_step)
            for group in optimizer.param_groups:
                group['lr'] = lr
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            if global_step % cfg.log_every == 0 or global_step == 1:
                train_loss = running_loss / max(running_count, 1)
                row = {'step': global_step, 'epoch': epoch + 1, 'train_loss': train_loss, 'lr': lr}
                history.append(row)
                print(json.dumps(row, sort_keys=True), flush=True)
                running_loss = 0.0
                running_count = 0

            if cfg.eval_every > 0 and (global_step % cfg.eval_every == 0 or global_step == 1):
                eval_metrics = evaluate(model, val_loader, device, dtype, action_tokenizer, cfg.max_eval_batches)
                row = {
                    'step': global_step,
                    'eval_loss': eval_metrics['loss'],
                    'eval_token_accuracy': eval_metrics['token_accuracy'],
                    'eval_action_mae': eval_metrics['action_mae'],
                    'eval_action_mse': eval_metrics['action_mse'],
                }
                history.append(row)
                print(json.dumps(row, sort_keys=True), flush=True)

            if cfg.save_every > 0 and global_step % cfg.save_every == 0:
                save_checkpoint(model, output_dir, cfg, global_step, replaced_modules)

            if cfg.max_steps is not None and global_step >= cfg.max_steps:
                break
        if cfg.max_steps is not None and global_step >= cfg.max_steps:
            break

    final_eval = evaluate(model, val_loader, device, dtype, action_tokenizer, cfg.max_eval_batches)
    save_checkpoint(model, output_dir, cfg, global_step, replaced_modules, metrics={'final_eval': final_eval})
    write_json(output_dir / 'metrics.json', {
        'final_step': global_step,
        'final_eval': final_eval,
        'parameter_summary': param_summary,
        'data_summary': {k: v for k, v in data_summary.items() if k != 'first_record'},
    })
    write_json(output_dir / 'train_history.json', {'history': history})
    plot_history(history, output_dir)
    print(json.dumps({'final_step': global_step, 'final_eval': final_eval, 'output_dir': str(output_dir)}, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
