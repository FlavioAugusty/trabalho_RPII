#!/usr/bin/env python3
"""
Executa o experimento completo de estimacao de preco de referencia e geracao de
alertas de sobrepreco, produzindo as metricas reais do relatorio.

Esta era a etapa ausente do repositorio: existiam os modulos de vetorizacao,
treino, alerta e SHAP, mas nenhum script que os encadeasse. Sem isso,
`reports/model_comparison.md` permanecia um template de placeholders.

Desenho experimental (plano de projeto, Secoes 4.4 e 4.5)
---------------------------------------------------------
Fatorial 2x2 -- {TF-IDF, BERTimbau} x {Random Forest, XGBoost} -- mais tres
baselines:

  B1  mediana historica por CATMAT            (pratica corrente)
  B2  Ridge sobre TF-IDF                      (texto + modelo linear)
  B3  P75 + 1,5 x IQR por familia             (regra nao parametrica)

Particao estritamente temporal; vetorizadores e estatisticas de baseline
ajustados SOMENTE no treino. O alvo de treino e opcionalmente winsorizado
(--winsorize); validacao e teste usam sempre o alvo original.

Execucao RETOMAVEL
------------------
Cada modelo grava suas predicoes de validacao e teste em disco e suas metricas
no JSON de resultados. Numa nova invocacao, modelos ja concluidos sao pulados.
Isso permite rodar em etapas -- necessario porque treinar tudo de uma vez pode
exceder o limite de tempo de uma unica execucao. Use --force para recalcular.

Uso:
    # tudo de uma vez
    python scripts/run_experiment.py --reuse-vectors

    # em etapas (retomavel)
    python scripts/run_experiment.py --reuse-vectors --models baselines,rf_tfidf
    python scripts/run_experiment.py --reuse-vectors --models xgb_tfidf
    python scripts/run_experiment.py --reuse-vectors --models rf_bert,xgb_bert
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from features.vectorize_tfidf import TFIDFVectorizer, load_features_by_partition
from models.baseline_catmat import CATMATMedianBaseline
from models.baseline_iqr import IQRFamilyBaseline
from models.baseline_ridge import RidgeTFIDFBaseline
from models.generate_alerts import AlertGenerator
from models.metrics import (alert_detection_metrics, build_expost_proxy_labels,
                            regression_metrics, winsorize_target)
from models.train_random_forest import RFPricePredictor
from models.train_xgboost import XGBPricePredictor
from models.tabular_plus import TabularEncoderPlus

K_VALUES = (10, 20, 50, 100)

# Modelos que dependem de embeddings BERT
BERT_MODELS = {'rf_bert', 'xgb_bert', 'xgb_bert_mae'}
TFIDF_MODELS = {'baseline_ridge_tfidf', 'rf_tfidf', 'xgb_tfidf', 'xgb_tfidf_mae',
                'xgb_tfidf_attr', 'xgb_tfidf_attr_mae'}

# Variantes `_attr` usam o TabularEncoderPlus (atributos explicaveis: preco
# tipico do item de catalogo, especificacao CATMAT, embalagem, UF e contexto
# da compra). `xgb_attr*` nao recebe texto nenhum: e o modelo 100% explicavel.
ATTR_MODELS = {'xgb_tfidf_attr', 'xgb_tfidf_attr_mae', 'xgb_attr', 'xgb_attr_mae'}

# Variantes `_mae` treinam com objetivo de erro ABSOLUTO (L1) em vez de
# quadratico. Existem para que a comparacao contra a baseline por familia --
# que prediz a mediana, otima em L1 -- seja feita com a perda casada a metrica.
ALL_MODELS = ['baseline_catmat', 'baseline_iqr', 'baseline_ridge_tfidf',
              'rf_tfidf', 'xgb_tfidf', 'rf_bert', 'xgb_bert',
              'xgb_tfidf_mae', 'xgb_bert_mae',
              'xgb_tfidf_attr', 'xgb_tfidf_attr_mae', 'xgb_attr', 'xgb_attr_mae']


def banner(text: str):
    print(f"\n{'=' * 68}\n{text}\n{'=' * 68}", flush=True)


def target(items):
    return np.array([i['log_preco_normalizado'] for i in items], dtype=float)


# ---------------------------------------------------------------------------
# Vetorizacao
# ---------------------------------------------------------------------------

def build_tfidf(partitions, out_dir: Path, max_features: int, ngram_range,
                reuse: bool = False):
    """Ajusta TF-IDF no treino e transforma as tres particoes."""
    banner('VETORIZACAO TF-IDF (fit apenas no treino)')
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = {p: out_dir / f'X_tfidf_{p}.npz' for p in ('train', 'val', 'test')}
    vec_path = out_dir / 'tfidf_vectorizer.pkl'

    if reuse and vec_path.exists() and all(p.exists() for p in paths.values()):
        mats = {p: sparse.load_npz(paths[p]) for p in paths}
        if all(mats[p].shape[0] == len(partitions[p]) for p in paths):
            print("  reaproveitando matrizes TF-IDF em cache")
            for p, m in mats.items():
                print(f"    {p:<6} {m.shape}")
            return mats
        print("  cache TF-IDF incompativel com as particoes -- recalculando")

    vec = TFIDFVectorizer(max_features=max_features, ngram_range=ngram_range)
    vec.fit(partitions['train'])
    mats = {p: vec.transform(partitions[p]) for p in ('train', 'val', 'test')}

    vec.save(str(vec_path))
    for p, m in mats.items():
        sparse.save_npz(paths[p], m)
    return mats


def build_bert(partitions, out_dir: Path, model_name: str, batch_size: int,
               reuse: bool = False):
    """Carrega (ou gera) embeddings BERTimbau para as tres particoes."""
    banner('VETORIZACAO BERTimbau')
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {p: out_dir / f'X_bert_{p}.npy' for p in ('train', 'val', 'test')}

    if reuse and all(p.exists() for p in paths.values()):
        mats = {p: np.load(paths[p]) for p in paths}
        if all(mats[p].shape[0] == len(partitions[p]) for p in paths):
            print("  reaproveitando embeddings BERT em cache")
            for p, m in mats.items():
                print(f"    {p:<6} {m.shape}")
            return mats
        print("  cache BERT incompativel com as particoes -- recalculando")

    # Import tardio: carregar torch/sentence-transformers custa ~10s.
    from features.vectorize_bert import BERTEmbedder

    emb = BERTEmbedder(model_name=model_name, batch_size=batch_size)
    mats = {}
    for p in ('train', 'val', 'test'):
        mats[p] = emb.encode(partitions[p])
        np.save(paths[p], mats[p])
    return mats


# ---------------------------------------------------------------------------
# Persistencia incremental
# ---------------------------------------------------------------------------

def pred_path(preds_dir: Path, name: str, tag: str, part: str) -> Path:
    return preds_dir / f'{name}_{tag}_{part}.npy'


def has_predictions(preds_dir: Path, name: str, tag: str, partitions) -> bool:
    """True se as predicoes de val e test ja existem com o tamanho correto."""
    for part in ('val', 'test'):
        if not partitions.get(part):
            continue
        p = pred_path(preds_dir, name, tag, part)
        if not p.exists():
            return False
        if np.load(p, mmap_mode='r').shape[0] != len(partitions[part]):
            return False
    return True


def score_and_store(name, predict_fn, partitions, proxy, results, preds_dir, tag):
    """Avalia em val e test, grava predicoes em disco e metricas em `results`."""
    preds_dir.mkdir(parents=True, exist_ok=True)
    for part in ('val', 'test'):
        items = partitions.get(part)
        if not items:
            continue
        y_true = target(items)
        y_pred = np.asarray(predict_fn(part, items), dtype=float)
        np.save(pred_path(preds_dir, name, tag, part), y_pred)

        reg = regression_metrics(y_true, y_pred)
        reg.update(alert_detection_metrics(items, y_true, y_pred,
                                           k_values=K_VALUES,
                                           proxy_labels=proxy[part]))
        reg['model'] = name
        reg['partition'] = part
        results[f'{name}::{part}'] = reg

        pk = reg.get('p_at_10')
        print(f"  [{name:<22}] {part:<5} MAE={reg['mae_log']:.4f} "
              f"RMSE={reg['rmse_log']:.4f} "
              f"P@10={'n/a' if pk is None else f'{pk:.3f}'}", flush=True)


def rescore_from_disk(name, partitions, proxy, results, preds_dir, tag):
    """Recalcula metricas a partir de predicoes salvas, sem retreinar."""
    for part in ('val', 'test'):
        items = partitions.get(part)
        if not items:
            continue
        y_pred = np.load(pred_path(preds_dir, name, tag, part))
        y_true = target(items)
        reg = regression_metrics(y_true, y_pred)
        reg.update(alert_detection_metrics(items, y_true, y_pred,
                                           k_values=K_VALUES,
                                           proxy_labels=proxy[part]))
        reg['model'] = name
        reg['partition'] = part
        reg['reaproveitado'] = True
        results[f'{name}::{part}'] = reg
    print(f"  [{name:<22}] predicoes reaproveitadas do disco", flush=True)


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description='Experimento completo de sobrepreco')
    ap.add_argument('--features', default='data/processed/features.jsonl.gz')
    ap.add_argument('--vectors-dir', default='data/processed/vectors')
    ap.add_argument('--preds-dir', default='data/processed/predictions')
    ap.add_argument('--models-dir', default='models')
    ap.add_argument('--reports-dir', default='reports')
    ap.add_argument('--max-features', type=int, default=10000)
    ap.add_argument('--ngram-min', type=int, default=3)
    ap.add_argument('--ngram-max', type=int, default=5)
    ap.add_argument('--bert-model', default='neuralmind/bert-base-portuguese-cased')
    ap.add_argument('--bert-batch-size', type=int, default=64)
    ap.add_argument('--reuse-vectors', action='store_true',
                    help='Reaproveita matrizes ja gravadas em --vectors-dir')
    ap.add_argument('--models', default='all',
                    help="Lista separada por virgula, ou 'all'. Aceita o atalho "
                         "'baselines'. Opcoes: " + ', '.join(ALL_MODELS))
    ap.add_argument('--force', action='store_true',
                    help='Retreina mesmo que existam predicoes salvas')
    ap.add_argument('--skip-alerts', action='store_true')
    ap.add_argument('--winsorize', action='store_true',
                    help='Winsoriza o alvo de TREINO (mitigacao da Secao 4.4)')
    ap.add_argument('--winsor-lower', type=float, default=1.0)
    ap.add_argument('--winsor-upper', type=float, default=99.0)
    ap.add_argument('--tag', default='run')
    args = ap.parse_args()

    t0 = time.time()

    # -------------------------------------------------- selecao de modelos
    if args.models.strip() == 'all':
        wanted = list(ALL_MODELS)
    else:
        wanted = []
        for token in args.models.split(','):
            token = token.strip()
            if not token:
                continue
            if token == 'baselines':
                wanted += ['baseline_catmat', 'baseline_iqr', 'baseline_ridge_tfidf']
            elif token in ALL_MODELS:
                wanted.append(token)
            else:
                print(f"❌ Modelo desconhecido: {token}")
                print(f"   Opcoes: {', '.join(ALL_MODELS)}, baselines, all")
                sys.exit(1)
    wanted = list(dict.fromkeys(wanted))

    features_path = Path(args.features)
    if not features_path.exists():
        print(f"❌ Arquivo de features nao encontrado: {features_path}")
        print("   Rode antes: python scripts/run_feature_engineering.py")
        sys.exit(1)

    vectors_dir = Path(args.vectors_dir)
    preds_dir = Path(args.preds_dir)
    models_dir = Path(args.models_dir)
    reports_dir = Path(args.reports_dir)
    for d in (vectors_dir, preds_dir, models_dir, reports_dir):
        d.mkdir(parents=True, exist_ok=True)

    results_json = reports_dir / f'experiment_{args.tag}.json'

    # ---------------------------------------------------------------- dados
    banner('CARGA DAS PARTICOES')
    partitions = load_features_by_partition(str(features_path))
    for p in ('train', 'val', 'test'):
        print(f"  {p:<6} {len(partitions.get(p, [])):>8,} itens")

    if not partitions.get('train') or not partitions.get('val'):
        print("❌ Particoes de treino/validacao vazias. Verifique a janela temporal.")
        sys.exit(1)

    y_train_orig = target(partitions['train'])

    # Winsorizacao (somente treino)
    winsor_stats = None
    y_train_fit = y_train_orig
    if args.winsorize:
        banner('WINSORIZACAO DO ALVO DE TREINO')
        y_train_fit, winsor_stats = winsorize_target(
            y_train_orig, args.winsor_lower, args.winsor_upper)
        print(f"  limites: [{winsor_stats['lower_bound']:.4f}, "
              f"{winsor_stats['upper_bound']:.4f}]")
        print(f"  itens truncados: {winsor_stats['n_clipped_low']} baixo / "
              f"{winsor_stats['n_clipped_high']} alto "
              f"({winsor_stats['pct_clipped']:.2f}%)")

    # Rotulos-proxy: calculados UMA vez e reusados por todos os modelos.
    banner('ROTULOS-PROXY DE SUSPEICAO (ex-post, por familia)')
    proxy = {}
    for p in ('val', 'test'):
        proxy[p] = (build_expost_proxy_labels(partitions[p])
                    if partitions.get(p) else np.array([], bool))
        if len(proxy[p]):
            print(f"  {p:<5} positivos: {proxy[p].sum():>6,} "
                  f"({100 * proxy[p].mean():.2f}% dos itens)")
    print("  AVISO: proxy ex-post, NAO sobrepreco confirmado. A baseline IQR")
    print("         compartilha essa logica -- sua precisao@k e circular.")

    # Resultados acumulados de execucoes anteriores
    results = {}
    if results_json.exists():
        try:
            previous = json.loads(results_json.read_text(encoding='utf-8'))
            results = previous.get('resultados', {})
            print(f"\n  {len(results)} resultados carregados de {results_json.name}")
        except (json.JSONDecodeError, OSError) as exc:
            print(f"\n  ⚠️  ignorando resultados anteriores ilegiveis: {exc}")

    print(f"\n  modelos solicitados: {', '.join(wanted)}")

    # ---------------------------------------------------------- vetorizacao
    # Carrega apenas o que os modelos pedidos precisam.
    need_tfidf = any(m in TFIDF_MODELS for m in wanted)
    need_bert = any(m in BERT_MODELS for m in wanted)

    # Se as predicoes ja existem, nem a matriz e necessaria.
    if not args.force:
        need_tfidf = need_tfidf and not all(
            has_predictions(preds_dir, m, args.tag, partitions)
            for m in wanted if m in TFIDF_MODELS)
        need_bert = need_bert and not all(
            has_predictions(preds_dir, m, args.tag, partitions)
            for m in wanted if m in BERT_MODELS)

    reps = {}
    ngram = (args.ngram_min, args.ngram_max)
    if need_tfidf:
        reps['tfidf'] = build_tfidf(partitions, vectors_dir, args.max_features,
                                    ngram, reuse=args.reuse_vectors)
    if need_bert:
        reps['bert'] = build_bert(partitions, vectors_dir, args.bert_model,
                                  args.bert_batch_size, reuse=args.reuse_vectors)

    # ------------------------------------------------------------- modelos
    def maybe_skip(name):
        """True se ja ha predicoes salvas -- entao so recalcula metricas."""
        if not args.force and has_predictions(preds_dir, name, args.tag, partitions):
            rescore_from_disk(name, partitions, proxy, results, preds_dir, args.tag)
            return True
        return False

    for name in wanted:
        if name == 'baseline_catmat':
            banner('BASELINE 1/3 -- MEDIANA HISTORICA POR CATMAT')
            if maybe_skip(name):
                continue
            m = CATMATMedianBaseline()
            m.fit(partitions['train'])
            score_and_store(name, lambda p, it: m.predict(it),
                            partitions, proxy, results, preds_dir, args.tag)
            m.save(str(models_dir / f'{name}_{args.tag}.pkl'))

        elif name == 'baseline_iqr':
            banner('BASELINE 3/3 -- P75 + 1,5 x IQR POR FAMILIA')
            if maybe_skip(name):
                continue
            m = IQRFamilyBaseline()
            m.fit(partitions['train'], y=y_train_fit)
            score_and_store(name, lambda p, it: m.predict(it),
                            partitions, proxy, results, preds_dir, args.tag)
            for part in ('val', 'test'):
                if partitions.get(part):
                    flags = m.flag_alerts(partitions[part])
                    results[f'{name}::{part}']['n_alertas_regra'] = int(flags.sum())
                    results[f'{name}::{part}']['cobertura_familia_pct'] = \
                        m.coverage(partitions[part])
            m.save(str(models_dir / f'{name}_{args.tag}.pkl'))

        elif name == 'baseline_ridge_tfidf':
            banner('BASELINE 2/3 -- RIDGE SOBRE TF-IDF')
            if maybe_skip(name):
                continue
            X = reps['tfidf']
            m = RidgeTFIDFBaseline()
            m.fit(partitions['train'], X['train'], y=y_train_fit)
            score_and_store(name, lambda p, it: m.predict(it, X[p]),
                            partitions, proxy, results, preds_dir, args.tag)
            m.save(str(models_dir / f'{name}_{args.tag}.pkl'))

        elif name in ('rf_tfidf', 'rf_bert'):
            rep = 'tfidf' if name.endswith('tfidf') else 'bert'
            banner(f'RANDOM FOREST + {rep.upper()}')
            if maybe_skip(name):
                continue
            X = reps[rep]
            t = time.time()
            m = RFPricePredictor()
            m.fit(partitions['train'], X['train'], y=y_train_fit)
            print(f"  treino: {time.time() - t:.1f}s", flush=True)
            score_and_store(name, lambda p, it: m.predict(it, X[p]),
                            partitions, proxy, results, preds_dir, args.tag)
            m.save(str(models_dir / f'{name}_{args.tag}.pkl'))

        elif name.startswith('xgb_'):
            if name.startswith('xgb_attr'):
                rep = None
            else:
                rep = 'tfidf' if 'tfidf' in name else 'bert'
            l1 = name.endswith('_mae')
            objective = 'reg:absoluteerror' if l1 else 'reg:squarederror'
            banner(f"XGBOOST + {rep.upper() if rep else 'SEM TEXTO'}"
                   f"{' + ATRIBUTOS EXPLICAVEIS' if name in ATTR_MODELS else ''}"
                   f"{'  [objetivo L1: erro absoluto]' if l1 else ''}")
            if maybe_skip(name):
                continue
            X = reps[rep] if rep else {'train': None, 'val': None, 'test': None}
            t = time.time()
            m = XGBPricePredictor(
                objective=objective,
                tabular=TabularEncoderPlus() if name in ATTR_MODELS else None)
            m.fit(partitions['train'], X['train'],
                  partitions['val'], X['val'], y_train=y_train_fit)
            print(f"  treino: {time.time() - t:.1f}s", flush=True)
            score_and_store(name, lambda p, it: m.predict(it, X[p]),
                            partitions, proxy, results, preds_dir, args.tag)
            m.save(str(models_dir / f'{name}_{args.tag}.pkl'))

    # ----------------------------------------- calibracao e geracao de alertas
    # Opera sobre PREDICOES SALVAS, entao nao precisa recarregar modelo nenhum.
    alert_summary = {}
    modelos_preditivos = [m for m in ALL_MODELS
                          if m.startswith(('rf_', 'xgb_'))
                          and has_predictions(preds_dir, m, args.tag, partitions)]

    if not args.skip_alerts and modelos_preditivos and partitions.get('test'):
        banner('CALIBRACAO DE LIMIARES E GERACAO DE ALERTAS')
        # Melhor modelo = menor MAE em VALIDACAO (o teste nunca escolhe modelo).
        cand = {m: results[f'{m}::val']['mae_log']
                for m in modelos_preditivos if f'{m}::val' in results}
        if cand:
            best = min(cand, key=cand.get)
            print(f"  melhor modelo por MAE(val): {best} (MAE={cand[best]:.4f})")
            print(f"  candidatos: " +
                  ', '.join(f'{k}={v:.4f}' for k, v in sorted(cand.items(),
                                                              key=lambda x: x[1])))

            y_val = target(partitions['val'])
            y_val_pred = np.load(pred_path(preds_dir, best, args.tag, 'val'))
            y_test = target(partitions['test'])
            y_test_pred = np.load(pred_path(preds_dir, best, args.tag, 'test'))

            gen = AlertGenerator(model_id=best)
            gen.calibrate_thresholds(y_val, y_val_pred)
            df_alerts = gen.generate_alerts(partitions['test'], y_test, y_test_pred)

            alerts_csv = reports_dir / f'{best}_{args.tag}_alerts.csv'
            gen.save_alerts(df_alerts, str(alerts_csv))
            gen.save_thresholds(str(models_dir / f'{best}_{args.tag}_thresholds.json'))

            alert_summary = {
                'modelo': best,
                'limiares': gen.thresholds,
                'n_alertas': int(len(df_alerts)),
                'arquivo_alertas': str(alerts_csv),
                'mae_val_por_modelo': cand,
            }
            if len(df_alerts):
                alert_summary['por_severidade'] = (
                    df_alerts['severidade'].value_counts().to_dict())

    # ------------------------------------------------------------- persiste
    payload = {
        'executado_em': datetime.now(timezone.utc).isoformat(),
        'features_path': str(features_path),
        'duracao_segundos': round(time.time() - t0, 1),
        'config': {
            'max_features': args.max_features,
            'ngram_range': list(ngram),
            'bert_model': args.bert_model,
            'winsorizado': bool(args.winsorize),
            'modelos_solicitados': wanted,
        },
        'tamanho_particoes': {p: len(partitions.get(p, []))
                              for p in ('train', 'val', 'test')},
        'winsorizacao': winsor_stats,
        'proxy_positivos': {p: int(proxy[p].sum()) for p in proxy},
        'resultados': results,
        'alertas': alert_summary,
    }
    with open(results_json, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=str)

    banner('RESUMO -- ORDENADO POR MAE EM VALIDACAO')
    rows = [(k.split('::')[0], v) for k, v in results.items() if k.endswith('::val')]
    rows.sort(key=lambda r: r[1]['mae_log'])
    print(f"{'modelo':<24}{'MAE':>9}{'RMSE':>9}{'R_i med':>10}{'P@10':>8}{'P@50':>8}")
    print('-' * 68)
    for name, m in rows:
        p10, p50 = m.get('p_at_10'), m.get('p_at_50')
        print(f"{name:<24}{m['mae_log']:>9.4f}{m['rmse_log']:>9.4f}"
              f"{m['price_ratio_median']:>10.3f}"
              f"{'  n/a' if p10 is None else f'{p10:>8.3f}'}"
              f"{'  n/a' if p50 is None else f'{p50:>8.3f}'}")

    print(f"\n✓ Resultados salvos em {results_json}")
    print(f"✓ Tempo total: {payload['duracao_segundos']}s")


if __name__ == '__main__':
    main()
