from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, Subset
from transformers import AutoConfig, AutoModelForVision2Seq, AutoProcessor

from models.openvla_lora_finetune import (
    ActionTokenizer,
    LoraRunConfig,
    ManifestActionDataset,
    OpenVLACollator,
    compute_action_metrics,
    inject_lora,
    load_yaml,
    move_batch_to_device,
    set_seed,
)
from utils.logger import ensure_dir, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Evaluate a manual OpenVLA LoRA adapter and create report figures.')
    parser.add_argument('--config', default='configs/train_openvla_lora.yaml')
    parser.add_argument('--checkpoint', default='outputs/openvla_lora_fluid_h200/checkpoint_step_000300/manual_lora_adapter.pt')
    parser.add_argument('--output-dir', default='outputs/openvla_lora_fluid_h200/report')
    parser.add_argument('--num-samples', type=int, default=256)
    parser.add_argument('--num-visuals', type=int, default=12)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--split-mode', choices=('random_timestep', 'episode_id'), default='random_timestep')
    parser.add_argument('--episode-holdout-ratio', type=float, default=0.1)
    return parser.parse_args()


def get_dtype(name: str) -> torch.dtype:
    if name == 'bfloat16':
        return torch.bfloat16
    if name == 'float16':
        return torch.float16
    return torch.float32


def choose_indices(dataset: ManifestActionDataset, args: argparse.Namespace) -> List[int]:
    rng = random.Random(args.seed)
    if args.split_mode == 'random_timestep':
        indices = list(range(len(dataset)))
        rng.shuffle(indices)
        return indices[: min(args.num_samples, len(indices))]

    demo_ids = sorted({str(row.get('demo_id')) for row in dataset.records})
    rng.shuffle(demo_ids)
    holdout_count = max(1, int(len(demo_ids) * args.episode_holdout_ratio))
    holdout = set(demo_ids[:holdout_count])
    indices = [idx for idx, row in enumerate(dataset.records) if str(row.get('demo_id')) in holdout]
    rng.shuffle(indices)
    return indices[: min(args.num_samples, len(indices))]


def load_model_with_adapter(root: Path, cfg: LoraRunConfig, checkpoint: Path, dtype: torch.dtype, device: torch.device):
    model = AutoModelForVision2Seq.from_pretrained(
        root / cfg.model_path,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        local_files_only=True,
    )
    for param in model.parameters():
        param.requires_grad = False
    inject_lora(model, cfg.lora_targets, cfg.lora_rank, cfg.lora_alpha, 0.0)
    state = torch.load(checkpoint, map_location='cpu')
    missing, unexpected = model.load_state_dict(state, strict=False)
    model = model.to(device=device, dtype=dtype)
    model.eval()
    return model, {'missing_keys': len(missing), 'unexpected_keys': len(unexpected)}


def predict_batch(model, batch: Dict[str, Any], action_tokenizer: ActionTokenizer) -> Dict[str, Any]:
    outputs = model(
        input_ids=batch['input_ids'],
        attention_mask=batch['attention_mask'],
        pixel_values=batch['pixel_values'],
        labels=batch['labels'],
        use_cache=False,
    )
    metrics = compute_action_metrics(
        outputs.logits,
        batch['input_ids'],
        batch['action_positions'],
        batch['action_tokens'],
        batch['actions'],
        action_tokenizer,
    )

    valid_token_ids = torch.tensor(action_tokenizer.action_token_ids, device=outputs.logits.device, dtype=torch.long)
    patch_offset = outputs.logits.shape[1] - batch['input_ids'].shape[1]
    pred_tokens: List[int] = []
    pred_actions: List[float] = []
    for i in range(outputs.logits.shape[0]):
        pos = max(int(batch['action_positions'][i].item()) + patch_offset - 1, 0)
        action_logits = outputs.logits[i, pos].index_select(dim=0, index=valid_token_ids)
        pred_token = int(valid_token_ids[int(torch.argmax(action_logits).item())].item())
        pred_tokens.append(pred_token)
        pred_actions.append(action_tokenizer.token_to_action(pred_token))
    return {
        'loss': float(outputs.loss.item()),
        **metrics,
        'pred_tokens': pred_tokens,
        'pred_actions': pred_actions,
    }


def make_scatter(rows: Sequence[Dict[str, Any]], out_path: Path) -> None:
    gt = np.asarray([r['gt_action'] for r in rows], dtype=np.float32)
    pred = np.asarray([r['pred_action'] for r in rows], dtype=np.float32)
    plt.figure(figsize=(5.5, 5.5))
    plt.scatter(gt, pred, s=14, alpha=0.65)
    lo, hi = -1.05, 1.05
    plt.plot([lo, hi], [lo, hi], color='black', linewidth=1.0, linestyle='--')
    plt.xlim(lo, hi)
    plt.ylim(lo, hi)
    plt.xlabel('ground-truth normalized angular velocity')
    plt.ylabel('predicted normalized angular velocity')
    plt.title('OpenVLA LoRA action prediction')
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def make_sample_grid(rows: Sequence[Dict[str, Any]], out_path: Path, cols: int = 3) -> None:
    if not rows:
        return
    thumb_w, thumb_h = 320, 214
    label_h = 58
    rows_n = int(np.ceil(len(rows) / cols))
    canvas = Image.new('RGB', (cols * thumb_w, rows_n * (thumb_h + label_h)), 'white')
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 15)
    except Exception:
        font = None
    for idx, row in enumerate(rows):
        x = (idx % cols) * thumb_w
        y = (idx // cols) * (thumb_h + label_h)
        img = Image.open(row['image_path']).convert('RGB')
        img.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        paste_x = x + (thumb_w - img.width) // 2
        canvas.paste(img, (paste_x, y))
        text = (
            f"{row['demo_id']} step {row['step']}\n"
            f"gt={row['gt_action']:+.3f} pred={row['pred_action']:+.3f} err={abs(row['gt_action'] - row['pred_action']):.3f}"
        )
        draw.text((x + 8, y + thumb_h + 6), text, fill='black', font=font)
    canvas.save(out_path, quality=92)


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    cfg = LoraRunConfig(**{**LoraRunConfig().__dict__, **load_yaml(root / args.config)})
    set_seed(args.seed)
    output_dir = ensure_dir(root / args.output_dir)

    dtype = get_dtype(cfg.torch_dtype)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    hf_config = AutoConfig.from_pretrained(root / cfg.model_path, trust_remote_code=True, local_files_only=True)
    processor = AutoProcessor.from_pretrained(root / cfg.model_path, trust_remote_code=True, local_files_only=True)
    action_tokenizer = ActionTokenizer(hf_config)
    dataset = ManifestActionDataset(
        dataset_root=root / cfg.dataset_root,
        manifest_path=root / cfg.dataset_root / cfg.manifest,
        action_tokenizer=action_tokenizer,
        action_key=cfg.action_key,
        prompt_template=cfg.prompt_template,
        max_samples=None,
    )
    indices = choose_indices(dataset, args)
    subset = Subset(dataset, indices)
    collator = OpenVLACollator(processor, max_length=cfg.max_length)
    loader = DataLoader(subset, batch_size=1, shuffle=False, collate_fn=collator, num_workers=0)

    model, load_info = load_model_with_adapter(root, cfg, root / args.checkpoint, dtype, device)
    rows: List[Dict[str, Any]] = []
    losses: List[float] = []
    token_accs: List[float] = []
    maes: List[float] = []
    mses: List[float] = []
    with torch.no_grad():
        for local_idx, batch in enumerate(loader):
            batch = move_batch_to_device(batch, device, dtype)
            pred = predict_batch(model, batch, action_tokenizer)
            losses.append(pred['loss'])
            token_accs.append(pred['token_accuracy'])
            maes.append(pred['action_mae'])
            mses.append(pred['action_mse'])
            item = dataset[indices[local_idx]]
            rows.append({
                'image_path': item['image_path'],
                'demo_id': item['demo_id'],
                'step': item['step'],
                'gt_action': float(item['action']),
                'pred_action': float(pred['pred_actions'][0]),
                'gt_token': int(item['action_token']),
                'pred_token': int(pred['pred_tokens'][0]),
            })

    metrics = {
        'checkpoint': str(root / args.checkpoint),
        'split_mode': args.split_mode,
        'num_samples': len(rows),
        'loss': float(np.mean(losses)) if losses else float('nan'),
        'token_accuracy': float(np.mean(token_accs)) if token_accs else float('nan'),
        'action_mae': float(np.mean(maes)) if maes else float('nan'),
        'action_mse': float(np.mean(mses)) if mses else float('nan'),
        'load_info': load_info,
    }
    write_json(output_dir / f'{args.split_mode}_metrics.json', metrics)
    with (output_dir / f'{args.split_mode}_predictions.jsonl').open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + '\n')
    make_scatter(rows, output_dir / f'{args.split_mode}_action_scatter.png')
    make_sample_grid(rows[: args.num_visuals], output_dir / f'{args.split_mode}_sample_grid.jpg')
    print(json.dumps(metrics, indent=2, sort_keys=True))
    print(f'Report written to: {output_dir}')


if __name__ == '__main__':
    main()
