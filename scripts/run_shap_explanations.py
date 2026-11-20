#!/usr/bin/env python3
"""
Gera explicacoes SHAP para os alertas de sobrepreco.

Atende ao ultimo objetivo especifico do plano de projeto: "demonstrar a
aplicacao da explicabilidade (SHAP) na formulacao de justificativas para cada
alerta emitido". A motivacao e administrativa, nao apenas tecnica -- um alerta
sem justificativa auditavel nao sustenta ato que precisa ser motivado
(Lei 14.133/2021).

Para cada alerta selecionado, grava:
  - decomposicao SHAP (contribuintes positivos e negativos, com valor numerico)
  - o valor base do modelo e o desvio total da predicao
  - uma justificativa em linguagem natural

Uso:
    python scripts/run_shap_explanations.py --model xgb_tfidf_mae --tag v2_pdm
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from features.vectorize_tfidf import TFIDFVectorizer, load_features_by_partition
from models.explain_shap import SHAPExplainer
from models.metrics import stack_features
from models.tabular import FEATURE_NAMES as TABULAR_FEATURE_NAMES
from models.train_random_forest import RFPricePredictor
from models.train_xgboost import XGBPricePredictor


def load_predictor(model_name: str, models_dir: Path, tag: str):
    """Carrega o preditor treinado a partir do pickle."""
    path = models_dir / f'{model_name}_{tag}.pkl'
    if not path.exists():
        raise FileNotFoundError(
            f"Modelo nao encontrado: {path}\n"
            f"   Rode antes: python scripts/run_experiment.py --models {model_name}")
    cls = RFPricePredictor if model_name.startswith('rf_') else XGBPricePredictor
    return cls.load(str(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='xgb_tfidf_mae')
    ap.add_argument('--tag', default='v2_pdm')
    ap.add_argument('--features', default='data/processed/features.jsonl.gz')
    ap.add_argument('--vectors-dir', default='data/processed/vectors')
    ap.add_argument('--models-dir', default='models')
    ap.add_argument('--reports-dir', default='reports')
    ap.add_argument('--top-n', type=int, default=30,
                    help='Quantos alertas explicar (ordenados por razao de preco)')
    ap.add_argument('--background', type=int, default=200)
    ap.add_argument('--min-price', type=float, default=None,
                    help='Filtra alertas por valor observado minimo')
    ap.add_argument('--max-price', type=float, default=None,
                    help='Filtra alertas por valor observado maximo. Util para '
                         'obter exemplos REPRESENTATIVOS: os maiores R_i sao '
                         'dominados por registros de valor implausivel, que '
                         'exigem verificacao documental antes de qualquer '
                         'leitura como sobrepreco')
    ap.add_argument('--suffix', default='explained',
                    help='Sufixo do arquivo de saida')
    ap.add_argument('--agrupar-texto', action='store_true',
                    help='Soma as contribuicoes de todos os n-gramas numa unica '
                         'barra "texto da descricao". A soma de valores SHAP e '
                         'exata (aditividade), entao a decomposicao continua '
                         'fechando no desvio da predicao.')
    args = ap.parse_args()

    models_dir = Path(args.models_dir)
    reports_dir = Path(args.reports_dir)
    vectors_dir = Path(args.vectors_dir)

    alerts_csv = reports_dir / f'{args.model}_{args.tag}_alerts.csv'
    if not alerts_csv.exists():
        print(f"❌ Alertas nao encontrados: {alerts_csv}")
        sys.exit(1)

    if args.model.startswith('xgb_attr'):
        rep = None
    else:
        rep = 'tfidf' if 'tfidf' in args.model else 'bert'
    print(f"Modelo: {args.model} | representacao: {rep}")

    predictor = load_predictor(args.model, models_dir, args.tag)
    partitions = load_features_by_partition(args.features)
    items_test = partitions['test']
    items_train = partitions['train']

    # Matrizes textuais
    if rep is None:
        X_text_test = X_text_train = None
        text_names = []
    elif rep == 'tfidf':
        X_text_test = sparse.load_npz(vectors_dir / 'X_tfidf_test.npz')
        X_text_train = sparse.load_npz(vectors_dir / 'X_tfidf_train.npz')
        vec = TFIDFVectorizer.load(str(vectors_dir / 'tfidf_vectorizer.pkl'))
        text_names = [f'ngram[{t}]' for t in vec.get_feature_names()]
    else:
        X_text_test = np.load(vectors_dir / 'X_bert_test.npy')
        X_text_train = np.load(vectors_dir / 'X_bert_train.npy')
        text_names = [f'bert_dim_{i}' for i in range(X_text_test.shape[1])]

    # Matriz completa (texto + tabular), igual a usada no treino
    X_tab_test = predictor._build_tabular_features(items_test, fit=False)
    X_tab_train = predictor._build_tabular_features(items_train, fit=False)
    tab_names = getattr(predictor.tabular, 'feature_names', None) or TABULAR_FEATURE_NAMES
    feature_names = list(text_names) + list(tab_names)
    descrever = getattr(predictor.tabular, 'descrever', None)
    X_test = stack_features(X_text_test, X_tab_test)
    X_train = stack_features(X_text_train, X_tab_train)
    print(f"Matriz de teste: {X_test.shape} | nomes: {len(feature_names)}")

    if X_test.shape[1] != len(feature_names):
        print(f"❌ Incompatibilidade: {X_test.shape[1]} colunas vs "
              f"{len(feature_names)} nomes. Abortando para nao atribuir "
              f"importancia ao atributo errado.")
        sys.exit(1)

    # SHAP TreeExplainer. O background so e usado para amostrar a distribuicao
    # de referencia; densificamos apenas essa fatia pequena.
    explainer = SHAPExplainer(predictor.model, model_type='tree')
    bg = X_train[:args.background]
    explainer._prepare_explainer(bg.toarray() if sparse.issparse(bg) else bg,
                                 max_background=args.background)

    # Alertas, do maior para o menor R_i
    df = pd.read_csv(alerts_csv)
    n_total = len(df)
    if args.min_price is not None:
        df = df[df['valor_observado'] >= args.min_price]
    if args.max_price is not None:
        df = df[df['valor_observado'] <= args.max_price]
    if len(df) != n_total:
        print(f"filtro de preco: {len(df)} de {n_total} alertas")
    df = df.nlargest(args.top_n, 'razao_preco').reset_index(drop=True)
    print(f"\nExplicando {len(df)} alertas de maior razao de preco...")

    id_to_row = {item['id']: i for i, item in enumerate(items_test)}

    registros = []
    for _, alert in df.iterrows():
        row = id_to_row.get(alert['item_id'])
        if row is None:
            continue

        x = X_test[row]
        if sparse.issparse(x):
            # No treino com CSR o XGBoost trata entradas NAO armazenadas como
            # AUSENTES (nao como zero). A linha densa precisa reproduzir isso,
            # senao a decomposicao explica uma predicao diferente da do modelo.
            x = x.tocsr()
            x_dense = np.full(x.shape[1], np.nan)
            x_dense[x.indices] = x.data
        else:
            x_dense = np.asarray(x, dtype=float).ravel()

        expl = explainer.explain_alert(
            x_dense, feature_names, x_dense, top_k=5,
            agrupar_prefixo={'ngram[': 'texto da descricao (n-gramas)'}
            if args.agrupar_texto else None,
            descrever=descrever)
        item = items_test[row]

        try:
            texto = explainer.generate_human_explanation(expl, item, feature_names)
        except Exception as exc:  # explicacao textual e acessorio, nao critica
            texto = f'(explicacao textual indisponivel: {exc})'

        registros.append({
            'item_id': alert['item_id'],
            'descricao': (item.get('descricao_bruta') or '')[:220],
            'pdm': item.get('catmat_nome_pdm') or '',
            'substantivo': item.get('substantivo_canonico') or '',
            'unidade': item.get('unidade_normalizada') or '',
            'quantidade': item.get('quantidade_contratada'),
            'valor_observado': alert['valor_observado'],
            'valor_predito': alert['valor_predito'],
            'razao_preco': alert['razao_preco'],
            'severidade': alert['severidade'],
            'shap_base_value': expl['base_value'],
            'shap_prediction_delta': expl['prediction_delta'],
            'shap_top_positivos': json.dumps(expl['top_positive_contributors'],
                                             ensure_ascii=False),
            'shap_top_negativos': json.dumps(expl['top_negative_contributors'],
                                             ensure_ascii=False),
            'explicacao_texto': texto,
        })

    out_csv = reports_dir / f'{args.model}_{args.tag}_alerts_{args.suffix}.csv'
    pd.DataFrame(registros).to_csv(out_csv, index=False)
    print(f"\n✓ {len(registros)} alertas explicados -> {out_csv}")

    # Amostra legivel para conferencia e para o relatorio
    if registros:
        print(f"\n{'=' * 70}\nEXEMPLO -- ALERTA DE MAIOR RAZAO DE PRECO\n{'=' * 70}")
        r = registros[0]
        print(f"Item      : {r['descricao'][:120]}")
        print(f"PDM       : {r['pdm']}")
        print(f"Unidade   : {r['unidade']}  | quantidade: {r['quantidade']}")
        print(f"Observado : R$ {r['valor_observado']:.4f}")
        print(f"Predito   : R$ {r['valor_predito']:.4f}")
        print(f"Razao R_i : {r['razao_preco']:.1f}x   ({r['severidade']})")
        print(f"\nContribuintes que ELEVARAM a predicao:")
        for c in json.loads(r['shap_top_positivos']):
            print(f"  {c['feature']:<28} SHAP={c['shap_value']:+.4f}  "
                  f"valor={c['feature_value']:.4f}")
        print(f"\nContribuintes que REDUZIRAM a predicao:")
        for c in json.loads(r['shap_top_negativos']):
            print(f"  {c['feature']:<28} SHAP={c['shap_value']:+.4f}  "
                  f"valor={c['feature_value']:.4f}")


if __name__ == '__main__':
    main()
