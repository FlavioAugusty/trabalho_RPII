#!/usr/bin/env python3
"""
Gera os alertas de UM modelo a partir das predicoes ja salvas.

`run_experiment.py` gera alertas apenas para o melhor modelo por MAE de
validacao. Para comparar a explicacao SHAP de modelos diferentes (ex.: o do
relatorio e o com atributos explicaveis) e preciso ter os alertas de cada um.
Mesma calibracao: limiares ajustados na validacao, aplicados no teste.

Uso:
    python scripts/gerar_alertas.py --model xgb_tfidf_attr_mae --tag atributos
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from features.vectorize_tfidf import load_features_by_partition
from models.generate_alerts import AlertGenerator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--features', default='data/processed/features.jsonl.gz')
    ap.add_argument('--preds-dir', default='data/processed/predictions')
    ap.add_argument('--models-dir', default='models')
    ap.add_argument('--reports-dir', default='reports')
    args = ap.parse_args()

    preds = Path(args.preds_dir)
    partitions = load_features_by_partition(args.features)

    def y(items):
        return np.array([i['log_preco_normalizado'] for i in items], dtype=float)

    y_val_pred = np.load(preds / f'{args.model}_{args.tag}_val.npy')
    y_test_pred = np.load(preds / f'{args.model}_{args.tag}_test.npy')

    gen = AlertGenerator(model_id=args.model)
    gen.calibrate_thresholds(y(partitions['val']), y_val_pred)
    df = gen.generate_alerts(partitions['test'], y(partitions['test']), y_test_pred)

    out = Path(args.reports_dir) / f'{args.model}_{args.tag}_alerts.csv'
    gen.save_alerts(df, str(out))
    gen.save_thresholds(str(Path(args.models_dir) / f'{args.model}_{args.tag}_thresholds.json'))
    print(f'{len(df)} alertas -> {out}')


if __name__ == '__main__':
    main()
