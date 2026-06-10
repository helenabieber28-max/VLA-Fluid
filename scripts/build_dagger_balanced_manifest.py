from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Build dagger-only and balanced manifests after DAgger collection.')
    parser.add_argument('--dataset-root', default='data/genesis_3d_demos_h200_dagger_full')
    parser.add_argument('--manifest', default='manifest.jsonl')
    parser.add_argument('--dagger-manifest', default='dagger_manifest.jsonl')
    parser.add_argument('--balanced-manifest', default='dagger_balanced_manifest.jsonl')
    parser.add_argument('--dagger-repeat', type=int, default=30)
    return parser.parse_args()


def load_rows(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_rows(path: Path, rows: List[Dict[str, Any]]) -> None:
    with path.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + '\n')


def main() -> None:
    args = parse_args()
    dataset_root = ROOT / args.dataset_root
    rows = load_rows(dataset_root / args.manifest)
    original = [r for r in rows if r.get('source') != 'dagger_policy_state_expert_label']
    dagger = [r for r in rows if r.get('source') == 'dagger_policy_state_expert_label']
    if not dagger:
        raise ValueError(f'No DAgger rows found in {dataset_root / args.manifest}')
    balanced = list(original)
    for _ in range(max(args.dagger_repeat, 1)):
        balanced.extend(dagger)
    write_rows(dataset_root / args.dagger_manifest, dagger)
    write_rows(dataset_root / args.balanced_manifest, balanced)
    summary = {
        'dataset_root': str(dataset_root),
        'source_manifest': args.manifest,
        'dagger_manifest': args.dagger_manifest,
        'balanced_manifest': args.balanced_manifest,
        'original_rows': len(original),
        'dagger_rows': len(dagger),
        'dagger_repeat': int(args.dagger_repeat),
        'balanced_rows': len(balanced),
    }
    (dataset_root / 'balanced_manifest_summary.json').write_text(json.dumps(summary, indent=2, sort_keys=True), encoding='utf-8')
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
