#!/usr/bin/env python3
"""
Etapa 4 do pre-processamento: monta o conjunto de atributos de cada item e
separa os dados por data em treino, validacao e teste.

Entrada:  data/interim/items_normalized.jsonl.gz  (saida da normalizacao)
Saida:    data/processed/features.jsonl.gz

A particao e temporal (e nao aleatoria): o modelo e avaliado em compras
posteriores as que viu no treino, como aconteceria na pratica.

Uso:
    python scripts/run_feature_engineering.py
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from features.build_features import load_and_build_features


def main():
    parser = argparse.ArgumentParser(description='Monta os atributos e a particao temporal')
    parser.add_argument('--input', default='data/interim/items_normalized.jsonl.gz')
    parser.add_argument('--output', default='data/processed/features.jsonl.gz')
    parser.add_argument('--train-start', default='2025-05')
    parser.add_argument('--train-end', default='2026-01')
    parser.add_argument('--val-start', default='2026-02')
    parser.add_argument('--val-end', default='2026-03')
    parser.add_argument('--test-start', default='2026-04')
    parser.add_argument('--test-end', default='2026-04')
    args = parser.parse_args()

    if not Path(args.input).exists():
        print(f"❌ Arquivo de entrada nao encontrado: {args.input}")
        print("   Rode antes: python scripts/run_normalization.py")
        sys.exit(1)

    print(f"Particao temporal: treino {args.train_start}..{args.train_end} | "
          f"validacao {args.val_start}..{args.val_end} | "
          f"teste {args.test_start}..{args.test_end}")

    _, stats = load_and_build_features(
        input_path=args.input,
        output_path=args.output,
        train_months=(args.train_start, args.train_end),
        val_months=(args.val_start, args.val_end),
        test_months=(args.test_start, args.test_end),
    )

    print(f"\n✓ {stats['total_items']:,} itens salvos em {args.output}")
    for part in ('train', 'val', 'test'):
        n = stats['partition_counts'].get(part, 0)
        pct = stats['partition_percentages'].get(part, 0)
        print(f"  {part:<5} {n:>7,} ({pct:.1f}%)")


if __name__ == '__main__':
    main()
