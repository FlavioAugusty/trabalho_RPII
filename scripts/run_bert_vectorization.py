#!/usr/bin/env python3
"""
Gera os embeddings BERTimbau por particao, de forma RETOMAVEL.

Codificar 79 mil descricoes com BERT-base em CPU leva mais de 30 minutos, o que
excede o limite de uma unica execucao em varios ambientes. Este script trata
uma particao por vez e pula o que ja existe em disco, permitindo retomar de
onde parou.

Uso:
    python scripts/run_bert_vectorization.py --partition train
    python scripts/run_bert_vectorization.py --partition all
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--features', default='data/processed/features.jsonl.gz')
    ap.add_argument('--output-dir', default='data/processed/vectors')
    ap.add_argument('--partition', default='all',
                    choices=['all', 'train', 'val', 'test'])
    ap.add_argument('--model', default='neuralmind/bert-base-portuguese-cased')
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--max-seq-length', type=int, default=128,
                    help='Descricoes tem ~20 tokens; 512 desperdicia computo')
    ap.add_argument('--threads', type=int, default=0,
                    help='Threads de CPU do torch (0 = padrao do torch)')
    ap.add_argument('--force', action='store_true',
                    help='Recalcula mesmo se o .npy ja existir')
    args = ap.parse_args()

    import torch
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    print(f"torch threads: {torch.get_num_threads()}")

    from features.vectorize_bert import BERTEmbedder, load_features_by_partition

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    partitions = load_features_by_partition(args.features)
    targets = ['train', 'val', 'test'] if args.partition == 'all' else [args.partition]

    # Carrega o modelo uma unica vez
    embedder = None

    for part in targets:
        dest = out_dir / f'X_bert_{part}.npy'
        items = partitions.get(part, [])

        if not items:
            print(f"\n[{part}] particao vazia -- nada a fazer")
            continue

        if dest.exists() and not args.force:
            existing = np.load(dest, mmap_mode='r')
            if existing.shape[0] == len(items):
                print(f"\n[{part}] ja existe com shape {existing.shape} -- pulando")
                continue
            print(f"\n[{part}] shape em disco {existing.shape} difere de "
                  f"{len(items)} itens -- recalculando")

        if embedder is None:
            print(f"\nCarregando {args.model}...")
            embedder = BERTEmbedder(model_name=args.model,
                                    batch_size=args.batch_size)
            embedder.model.max_seq_length = args.max_seq_length
            print(f"max_seq_length ajustado para {embedder.model.max_seq_length}")

        print(f"\n[{part}] codificando {len(items):,} itens...")
        t0 = time.time()
        X = embedder.encode(items)
        dt = time.time() - t0

        np.save(dest, X)
        print(f"[{part}] ✓ {X.shape} salvo em {dest}")
        print(f"[{part}]   {dt:.1f}s ({len(items) / dt:.1f} itens/s)")

    print("\n✓ Vetorizacao BERT concluida para:", ', '.join(targets))


if __name__ == '__main__':
    main()
