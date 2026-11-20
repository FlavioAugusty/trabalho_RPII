#!/usr/bin/env python3
"""
Importancia GLOBAL dos atributos: media do |SHAP| sobre uma amostra do teste.

Complementa a explicacao de um alerta isolado: mostra quais atributos o
modelo usa em geral e, para os modelos com texto, que fracao da explicacao
ainda vem dos n-gramas (somados numa unica parcela "texto").

Uso:
    python scripts/importancia_shap.py --model xgb_tfidf_attr_mae --tag atributos
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

import shap

from features.vectorize_tfidf import load_features_by_partition
from models.metrics import stack_features
from models.tabular import FEATURE_NAMES as BASE_NAMES
from models.train_xgboost import XGBPricePredictor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--features', default='data/processed/features.jsonl.gz')
    ap.add_argument('--vectors-dir', default='data/processed/vectors')
    ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    pred = XGBPricePredictor.load(str(ROOT / 'models' / f'{args.model}_{args.tag}.pkl'))
    items = load_features_by_partition(args.features)['test']
    rng = np.random.default_rng(42)
    idx = np.sort(rng.choice(len(items), min(args.n, len(items)), replace=False))
    sub = [items[i] for i in idx]

    tem_texto = 'tfidf' in args.model
    X_tab = pred._build_tabular_features(sub, fit=False)
    if tem_texto:
        X_text = sparse.load_npz(Path(args.vectors_dir) / 'X_tfidf_test.npz')[idx]
        X = stack_features(X_text, X_tab).tocsr()
        # Entradas nao armazenadas do CSR sao AUSENTES para o XGBoost.
        dense = np.full(X.shape, np.nan)
        rows, cols = X.nonzero()
        dense[rows, cols] = np.asarray(X[rows, cols]).ravel()
        n_texto = X_text.shape[1]
    else:
        dense = np.asarray(X_tab, dtype=float)
        n_texto = 0

    sv = shap.TreeExplainer(pred.model).shap_values(dense)
    absv = np.abs(sv).mean(axis=0)
    nomes = getattr(pred.tabular, 'feature_names', None) or list(BASE_NAMES)
    imp = {'texto (n-gramas)': float(absv[:n_texto].sum())} if n_texto else {}
    for nome, v in zip(nomes, absv[n_texto:]):
        imp[nome] = float(v)
    total = sum(imp.values())
    ordenado = sorted(imp.items(), key=lambda t: -t[1])
    print(f'{args.model}: media |SHAP| em {len(sub)} itens do teste')
    for nome, v in ordenado[:20]:
        print(f'  {nome:<28} {v:.4f}  ({100 * v / total:5.1f}%)')

    out = Path(args.out or ROOT / 'reports' / f'importancia_shap_{args.model}_{args.tag}.json')
    out.write_text(json.dumps({'modelo': args.model, 'n_itens': len(sub),
                               'media_abs_shap': dict(ordenado)},
                              indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'-> {out}')


if __name__ == '__main__':
    main()
